"""Native NPU operator-level context parallelism (CP) for KDA training.

Unlike the Ulysses sequence parallelism (per-layer all-to-all on full
activations), CP keeps the sequence sharded across SP ranks and exchanges
only the tiny recurrent boundary states:

* forward: the KDA/conv state at the left boundary arrives from the previous
  rank; the state at the right boundary is sent to the next rank;
* backward: the state gradient ``dht`` arrives from the next rank; the
  gradient w.r.t. the left-boundary state ``dh0`` is sent back.

The communication volume is O(B * H * K * V) per direction per layer
independent of the sequence length, versus O(T * H * V) for Ulysses.
The AscendC path supports optional packed A3 kernels.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from torchturbo.ops.packed_params import get_packed_params

from ._kda_cp_a3 import (
    _cp_advance_h,
    _cp_dhu_supported,
    _cp_dhu_wave,
    _cp_edges,
    _cp_finalize_or_default,
    _cp_h_supported,
)


KDA_CP_ASYNC = False
KDA_CP_CONV_PARALLEL = False
KDA_CP_REUSE_CONV = False
KDA_CP_FAST_FINALIZE = False
KDA_CP_WAVE_H = False
KDA_CP_BOUNDARY_GRAD = False
KDA_CP_EARLY_SEND = False


def set_kda_cp_early_send(enabled: bool) -> None:
    global KDA_CP_EARLY_SEND
    KDA_CP_EARLY_SEND = bool(enabled)


def set_kda_cp_boundary_grad(enabled: bool) -> None:
    global KDA_CP_BOUNDARY_GRAD
    KDA_CP_BOUNDARY_GRAD = bool(enabled)


def set_kda_cp_wave_h(enabled: bool) -> None:
    global KDA_CP_WAVE_H
    KDA_CP_WAVE_H = bool(enabled)


def set_kda_cp_fast_finalize(enabled: bool) -> None:
    global KDA_CP_FAST_FINALIZE
    KDA_CP_FAST_FINALIZE = bool(enabled)


def set_kda_cp_reuse_conv(enabled: bool) -> None:
    global KDA_CP_REUSE_CONV
    KDA_CP_REUSE_CONV = bool(enabled)


def set_kda_cp_conv_parallel(enabled: bool) -> None:
    global KDA_CP_CONV_PARALLEL
    KDA_CP_CONV_PARALLEL = bool(enabled)


def set_kda_cp_async(enabled: bool) -> None:
    """Switch the state exchange from blocking to deferred (reordered) p2p.

    Post the state receive before independent preparation in each direction.
    Early send additionally starts the forward transfer before finalization.
    Convolution sends the input tail before running the local operator.
    """
    global KDA_CP_ASYNC
    KDA_CP_ASYNC = bool(enabled)


def _global_rank(group: dist.ProcessGroup, rank: int) -> int:
    """Map an SP-group rank to the global rank that torch.distributed p2p calls expect."""
    return dist.get_global_rank(group, rank) if group is not None else rank


def _irecv_state(group: dist.ProcessGroup, src: int, shape, dtype, device):
    buf = torch.empty(shape, dtype=dtype, device=device)
    return buf, dist.irecv(buf, src=_global_rank(group, src), group=group)


class _StateSend(NamedTuple):
    """Keep the actual contiguous send buffer alive through the stream wait."""

    payload: torch.Tensor
    request: dist.Work

    def wait(self) -> None:
        self.request.wait()


def _isend_state(
    group: dist.ProcessGroup, dst: int, tensor: torch.Tensor, dtype=None
) -> _StateSend:
    payload = tensor.detach()
    if dtype is not None and payload.dtype != dtype:
        payload = payload.to(dtype)
    payload = payload.contiguous()
    return _StateSend(payload, dist.isend(payload, dst=_global_rank(group, dst), group=group))


def _shard_state_flags(
    cu_seqlens_host: list[int] | None,
    sp_rank: int,
    sp_size: int,
    local_tokens: int,
) -> tuple[bool, bool]:
    """Whether this shard starts/ends strictly inside a sequence.

    A state only crosses a rank boundary when the global sequence actually
    continues there; exact boundary alignment needs no exchange.
    """
    if sp_size == 1:
        return False, False
    start = sp_rank * local_tokens
    end = start + local_tokens
    if cu_seqlens_host is None:
        return sp_rank > 0, sp_rank < sp_size - 1
    boundaries = set(cu_seqlens_host)
    return start not in boundaries, end not in boundaries


def _local_shard_cu(
    cu_seqlens_host: list[int] | None,
    sp_rank: int,
    local_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[int]] | None:
    """Packed boundaries of this rank's shard, clipped to it and re-based at 0.

    The recurrent kernels check that the last entry equals the local token count;
    the whole-pack offsets do not satisfy that once the sequence is sharded.
    """
    if cu_seqlens_host is None:
        return None
    start = sp_rank * local_tokens
    end = start + local_tokens
    local = [0] + [b - start for b in cu_seqlens_host if start < b < end] + [local_tokens]
    return torch.tensor(local, dtype=torch.int64, device=device), local


def _recv_state(group: dist.ProcessGroup, src: int, shape, dtype, device):
    buf = torch.empty(shape, dtype=dtype, device=device)
    dist.recv(buf, src=_global_rank(group, src), group=group)
    return buf


def _send_state(group: dist.ProcessGroup, dst: int, tensor: torch.Tensor, dtype=None):
    payload = tensor.detach()
    if dtype is not None:
        payload = payload.to(dtype)
    dist.send(payload.contiguous(), dst=_global_rank(group, dst), group=group)


class CausalConv1dCPFunction(torch.autograd.Function):
    """Causal conv1d with CP boundary-state exchange.

    Forward receives the previous rank's trailing ``kernel_width`` tokens
    as the conv state and ships its own trailing window downstream. Backward
    replays the local conv under autograd so the boundary-state gradients
    (``dht`` in, ``dh0`` out) ride the same p2p chain in reverse.

    ``cu_seqlens`` is ``(device_tensor, host_list)`` of the LOCAL shard. With
    it the operator keeps one state per packed segment: the exchanged state
    belongs to the first segment (the one continuing from the previous rank)
    and the state leaving this shard is the last segment's.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        need_state_in: bool,
        need_state_out: bool,
        sp_group: dist.ProcessGroup,
        sp_rank: int,
        cu_seqlens: tuple[torch.Tensor, list[int]] | None = None,
    ) -> torch.Tensor:
        from torchturbo.ops import ops

        width = weight.shape[-1]
        # The tensor feeds the operator, the host list the boundary-window bookkeeping.
        cu = cu_seqlens[0] if cu_seqlens is not None else None
        cu_host = cu_seqlens[1] if cu_seqlens is not None else None
        # Wire format between ranks: a single [1, C, width] state.
        wire_shape = (1, x.shape[-1], width)

        def to_full(single):
            """Per-segment state: the exchanged one in slot 0, zeros for segments starting here."""
            if cu_host is None or single is None:
                return single
            full = single.new_zeros((len(cu_host) - 1, *wire_shape[1:]))
            full[0] = single[0]
            return full

        send_req = None
        state_full = None
        if KDA_CP_ASYNC:
            if need_state_out:
                # conv final_state is exactly the last `width` input tokens, left-padded with
                # zeros when the last packed segment is shorter than the kernel width.
                tail = x[:, -width:, :]
                if cu_host is not None and cu_host[-1] - cu_host[-2] < width:
                    tail = tail.clone()
                    tail[:, : width - (cu_host[-1] - cu_host[-2])] = 0
                send_req = _isend_state(
                    sp_group,
                    sp_rank + 1,
                    tail.transpose(1, 2),
                    x.dtype,
                )
            h_in = None
            if need_state_in:
                h_in, req = _irecv_state(sp_group, sp_rank - 1, wire_shape, x.dtype, x.device)
                req.wait()
            state_full = to_full(h_in)
            with torch.no_grad():
                y, _ = ops.causal_conv1d(
                    x=x,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    initial_state=state_full,
                    output_final_state=False,
                    cu_seqlens=cu,
                )
            if send_req is not None:
                send_req.wait()
        else:
            h_in = None
            if need_state_in:
                h_in = _recv_state(sp_group, sp_rank - 1, wire_shape, x.dtype, x.device)
            state_full = to_full(h_in)
            with torch.no_grad():
                y, final_state = ops.causal_conv1d(
                    x=x,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    initial_state=state_full,
                    output_final_state=need_state_out,
                    cu_seqlens=cu,
                )
            if need_state_out:
                if cu_host is not None:
                    final_state = final_state[-1:]
                _send_state(sp_group, sp_rank + 1, final_state, x.dtype)
        ctx.save_for_backward(x, weight, bias, state_full)
        ctx.activation = activation
        ctx.cu_seqlens = cu_seqlens
        ctx.flags = (need_state_in, need_state_out)
        ctx.comm = (sp_group, sp_rank)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        from torchturbo.ops import ops

        x, weight, bias, state_in = ctx.saved_tensors
        need_state_in, need_state_out = ctx.flags
        sp_group, sp_rank = ctx.comm
        cu = ctx.cu_seqlens[0] if ctx.cu_seqlens is not None else None
        packed = ctx.cu_seqlens is not None
        dht = None
        dht_req = None
        if need_state_out:
            if KDA_CP_ASYNC:
                dht, dht_req = _irecv_state(
                    sp_group,
                    sp_rank + 1,
                    (1, x.shape[-1], weight.shape[-1]),
                    x.dtype,
                    x.device,
                )
            else:
                dht = _recv_state(
                    sp_group,
                    sp_rank + 1,
                    (1, x.shape[-1], weight.shape[-1]),
                    x.dtype,
                    x.device,
                )
        with torch.enable_grad():
            xg = x.detach().requires_grad_()
            wg = weight.detach().requires_grad_()
            bg = bias.detach().requires_grad_() if bias is not None else None
            sg = state_in.detach().requires_grad_() if need_state_in else None
            y, fs = ops.causal_conv1d(
                x=xg,
                weight=wg,
                bias=bg,
                activation=ctx.activation,
                initial_state=sg,
                output_final_state=need_state_out,
                cu_seqlens=cu,
            )
            outputs = [y] + ([fs] if need_state_out else [])
            if dht_req is not None:
                dht_req.wait()
            if need_state_out and packed:
                dht_full = torch.zeros_like(fs)
                dht_full[-1] = dht[0]
                dht = dht_full
            grad_outputs = [dy] + ([dht] if need_state_out else [])
            inputs = [xg, wg] + ([bg] if bg is not None else []) + ([sg] if sg is not None else [])
            grads = torch.autograd.grad(outputs, inputs, grad_outputs, allow_unused=True)
        dx, dw = grads[0], grads[1]
        db = grads[2] if bg is not None else None
        ds = grads[-1] if sg is not None else None
        if need_state_in:
            if packed and ds is not None:
                # Only the first segment's initial-state gradient goes upstream.
                ds = ds[:1]
            if KDA_CP_ASYNC:
                _isend_state(sp_group, sp_rank - 1, ds, x.dtype).wait()
            else:
                _send_state(sp_group, sp_rank - 1, ds, x.dtype)
        return dx, dw, db, None, None, None, None, None, None


class _QKVConvCPComm:
    def __init__(self, xs, weights, need_state_in, need_state_out, sp_group, sp_rank, cu_seqlens):
        cu_host = cu_seqlens[1] if cu_seqlens is not None else None
        self.receives = []
        self.sends = []
        for x, weight in zip(xs, weights):
            width = weight.shape[-1]
            h_in = req = None
            if need_state_in:
                h_in, req = _irecv_state(
                    sp_group,
                    sp_rank - 1,
                    (1, x.shape[-1], width),
                    x.dtype,
                    x.device,
                )
            self.receives.append((h_in, req))
            if need_state_out:
                tail = x[:, -width:, :]
                if cu_host is not None and cu_host[-1] - cu_host[-2] < width:
                    tail = tail.clone()
                    tail[:, : width - (cu_host[-1] - cu_host[-2])] = 0
                self.sends.append(_isend_state(sp_group, sp_rank + 1, tail.transpose(1, 2)))


class _PackedConvContext:
    """Keep one provider's metadata while QKV owns its saved tensors.

    The outer Function manages all three convolutions so HCCL submission
    order stays Q, K, V. Only non-tensor attributes survive on this object.
    """

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def set_materialize_grads(self, enabled):
        if enabled:
            raise RuntimeError("Unexpected materialized convolution gradients")

    def run(self, x, weight, bias, activation, state, cu, saved):
        from torchturbo.ops.providers.npu._fla_gdn import _conv_head_num
        from torchturbo.ops.providers.npu._fla_gdn.ascendc_causal_conv1d_function import (
            AscendCCausalConv1dFunction,
        )

        pack = get_packed_params(cu, x.size(1), device=x.device)
        # CP already sent the last window. No consumer needs the per-sequence
        # final_state values. The same provider backward accepts dht directly.
        y, _ = AscendCCausalConv1dFunction.forward(
            self,
            x,
            weight,
            _conv_head_num(x.size(-1)),
            bias,
            None,
            state,
            activation,
            pack.cu_seqlens,
            False,
            pack.cu_seqlens_list,
        )
        self.start = len(saved)
        saved.extend(self.saved_tensors)
        self.stop = len(saved)
        del self.saved_tensors
        return y.transpose(1, 2).reshape_as(x).contiguous()

    def grad(self, saved, dy, dht):
        from copy import copy
        from torchturbo.ops.providers.npu._fla_gdn.ascendc_causal_conv1d_function import (
            AscendCCausalConv1dFunction,
        )

        # Recreate just the provider's view of this invocation. The original
        # context remains tensor-free even if the graph is retained.
        local = copy(self)
        local.saved_tensors = saved[self.start : self.stop]
        dy = dy.reshape(dy.size(0), dy.size(1), self.head_num, -1).transpose(1, 2)
        dx, dw, _, db, _, ds, *_ = AscendCCausalConv1dFunction.backward(local, dy, dht)
        return dx, dw, db, ds


class QKVCausalConv1dCPFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
        q_bias: torch.Tensor | None,
        k_bias: torch.Tensor | None,
        v_bias: torch.Tensor | None,
        activation: str | None,
        need_state_in: bool,
        need_state_out: bool,
        sp_group: dist.ProcessGroup,
        sp_rank: int,
        cu_seqlens: tuple[torch.Tensor, list[int]] | None = None,
    ):
        from torchturbo.ops import ops

        xs = (q, k, v)
        weights = (q_weight, k_weight, v_weight)
        cu = cu_seqlens[0] if cu_seqlens is not None else None
        cu_host = cu_seqlens[1] if cu_seqlens is not None else None
        comm = _QKVConvCPComm(
            xs,
            weights,
            need_state_in,
            need_state_out,
            sp_group,
            sp_rank,
            cu_seqlens,
        )
        receives = comm.receives
        sends = comm.sends
        reuse = KDA_CP_REUSE_CONV and cu is not None and any(x.requires_grad for x in xs)
        ctx.conv_contexts = []
        retained = []
        states = []
        ys = []
        for x, weight, bias, (h_in, req) in zip(xs, weights, (q_bias, k_bias, v_bias), receives):
            if req is not None:
                req.wait()
            state = h_in
            if cu_host is not None and h_in is not None:
                state = h_in.new_zeros((len(cu_host) - 1, *h_in.shape[1:]))
                state[0] = h_in[0]
            if reuse:
                context = _PackedConvContext()
                ys.append(context.run(x, weight, bias, activation, state, cu, retained))
                ctx.conv_contexts.append(context)
                continue
            states.append(state)
            with torch.no_grad():
                y, _ = ops.causal_conv1d(
                    x=x,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    initial_state=state,
                    output_final_state=False,
                    cu_seqlens=cu,
                )
            ys.append(y)
        for req in sends:
            req.wait()
        if reuse:
            # Retain only the provider inputs. Receive shapes come from the
            # incoming gradients and the convolution widths.
            ctx.widths = tuple(weight.shape[-1] for weight in weights)
            ctx.save_for_backward(*retained)
        else:
            ctx.save_for_backward(*xs, *weights, q_bias, k_bias, v_bias, *states)
        ctx.activation = activation
        ctx.cu_seqlens = cu_seqlens
        ctx.flags = (need_state_in, need_state_out)
        ctx.comm = (sp_group, sp_rank)
        return tuple(ys)

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        from torchturbo.ops import ops

        saved = ctx.saved_tensors
        dys = (dq, dk, dv)
        if ctx.conv_contexts:
            xs = dys
            widths = ctx.widths
            weights = biases = states = (None,) * 3
        else:
            xs = saved[:3]
            weights = saved[3:6]
            biases = saved[6:9]
            states = saved[9:12]
            widths = tuple(weight.shape[-1] for weight in weights)
        need_state_in, need_state_out = ctx.flags
        sp_group, sp_rank = ctx.comm
        cu = ctx.cu_seqlens[0] if ctx.cu_seqlens is not None else None
        packed = ctx.cu_seqlens is not None
        receives = []
        for x, width in zip(xs, widths):
            if need_state_out:
                receives.append(
                    _irecv_state(
                        sp_group,
                        sp_rank + 1,
                        (1, x.shape[-1], width),
                        x.dtype,
                        x.device,
                    )
                )
            else:
                receives.append((None, None))
        dxs, dws, dbs = [], [], []
        sends = []
        edges = None
        if (
            KDA_CP_BOUNDARY_GRAD
            and KDA_CP_ASYNC
            and KDA_CP_EARLY_SEND
            and need_state_in
            and packed
            and ctx.conv_contexts
        ):
            edges = _cp_edges(ctx.conv_contexts, saved, dys, ctx.cu_seqlens[1])
            if edges is not None:
                for lane in range(3):
                    payload = edges[lane : lane + 1]
                    sends.append(_isend_state(sp_group, sp_rank - 1, payload))
        for x, weight, bias, state, dy, (dht, dht_req) in zip(
            xs,
            weights,
            biases,
            states,
            dys,
            receives,
        ):
            if ctx.conv_contexts:
                index = len(dxs)
                if dht_req is not None:
                    full = dht.new_zeros((len(ctx.cu_seqlens[1]) - 1, *dht.shape[1:]))
                    dht_req.wait()
                    full[-1] = dht[0]
                    dht = full
                dx, dw, db, ds = ctx.conv_contexts[index].grad(saved, dy, dht)
            else:
                with torch.enable_grad():
                    xg = x.detach().requires_grad_()
                    wg = weight.detach().requires_grad_()
                    bg = bias.detach().requires_grad_() if bias is not None else None
                    sg = state.detach().requires_grad_() if need_state_in else None
                    y, fs = ops.causal_conv1d(
                        x=xg,
                        weight=wg,
                        bias=bg,
                        activation=ctx.activation,
                        initial_state=sg,
                        output_final_state=need_state_out,
                        cu_seqlens=cu,
                    )
                    outputs = [y] + ([fs] if need_state_out else [])
                    if dht_req is not None:
                        dht_req.wait()
                    if need_state_out and packed:
                        dht_full = torch.zeros_like(fs)
                        dht_full[-1] = dht[0]
                        dht = dht_full
                    grad_outputs = [dy] + ([dht] if need_state_out else [])
                    inputs = (
                        [xg, wg]
                        + ([bg] if bg is not None else [])
                        + ([sg] if sg is not None else [])
                    )
                    grads = torch.autograd.grad(outputs, inputs, grad_outputs, allow_unused=True)
                dx, dw = grads[0], grads[1]
                db = grads[2] if bg is not None else None
                ds = grads[-1] if sg is not None else None
            dxs.append(dx)
            dws.append(dw)
            dbs.append(db)
            if need_state_in and edges is None:
                if packed and ds is not None:
                    ds = ds[:1]
                sends.append(_isend_state(sp_group, sp_rank - 1, ds, x.dtype))
        for req in sends:
            req.wait()
        return (*dxs, *dws, *dbs, None, None, None, None, None, None)


_KDA_REPLAY = ContextVar("kda_cp_replay", default=None)


def with_kda_replay_state(fn: Callable) -> Callable:
    """One closure per reentrant checkpoint, never shared between microbatches."""
    states = []

    def invoke(*args, **kwargs):
        replay = torch.is_grad_enabled()
        if not replay:
            states.clear()
        token = _KDA_REPLAY.set((states, iter(states) if replay else None))
        try:
            return fn(*args, **kwargs)
        finally:
            _KDA_REPLAY.reset(token)

    return invoke


class ChunkKDACPFunction(torch.autograd.Function):
    """Chunked KDA with CP recurrent-state exchange (native AscendC chain).

    Mirrors ``ChunkKDAFunction`` in ``torchturbo.ops.providers.npu.kda`` but
    threads the recurrent state across ranks: ``initial_state`` in forward,
    and ``dht``/``dh0`` through ``npu_chunk_gated_delta_rule_bwd_dhu`` in
    backward. Token tensors arrive head-major ([B,H,T,D]); gate/beta arrive
    token-major and are transposed inside, matching the stock provider.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        scale: float,
        lower_bound: float | None,
        cu_seqlens_host: list[int] | None,
        chunk_indices: list[int] | None,
        need_state_in: bool,
        need_state_out: bool,
        sp_group: dist.ProcessGroup,
        sp_rank: int,
    ) -> torch.Tensor:
        from fla_npu.ops.ascendc import (
            npu_chunk_gated_delta_rule_fwd_h,
            npu_chunk_kda_fwd_finalize,
            npu_chunk_kda_fwd_prepare,
        )

        packed = cu_seqlens_host is not None
        layout = "NTD" if packed else "BNSD"
        output_layout = "TND" if packed else "BSND"
        ctx.g_dtype, ctx.beta_dtype = g.dtype, beta.dtype
        g = g.transpose(1, 2)
        beta = beta.transpose(1, 2)
        if packed:
            g, beta = g.squeeze(0), beta.squeeze(0)
        g, beta = g.contiguous(), beta.contiguous()

        num_heads = q.shape[1] if not packed else q.shape[0]
        key_dim, value_dim = q.shape[-1], v.shape[-1]
        num_seq = q.shape[0] if not packed else 1
        state_in = h_in = None
        state_req = None
        if need_state_in:
            if KDA_CP_ASYNC:
                h_in, state_req = _irecv_state(
                    sp_group,
                    sp_rank - 1,
                    (num_seq, num_heads, key_dim, value_dim),
                    torch.float32,
                    q.device,
                )
            else:
                h_in = _recv_state(
                    sp_group,
                    sp_rank - 1,
                    (num_seq, num_heads, key_dim, value_dim),
                    torch.float32,
                    q.device,
                )
            if not packed:
                state_in = h_in
        # Preserve receive/send order. Only the outgoing last sequence is
        # shared. Local scan and all gradients use the real incoming state.
        replay = (
            _KDA_REPLAY.get()
            if (packed and need_state_out and KDA_CP_ASYNC and KDA_CP_EARLY_SEND)
            else None
        )
        send_req = None
        if replay is not None:
            states, cursor = replay
            key = (
                id(sp_group),
                sp_rank,
                tuple(cu_seqlens_host),
                num_heads,
                key_dim,
                value_dim,
                q.dtype,
                q.device,
            )
            if cursor is not None:
                entry = next(cursor, None)
                if entry is not None and entry[0] == key:
                    send_req = _isend_state(sp_group, sp_rank + 1, entry[1], torch.float32)

        prep = npu_chunk_kda_fwd_prepare(
            q,
            k,
            v,
            g,
            beta,
            scale,
            64,
            layout=layout,
            cu_seqlens=cu_seqlens_host,
            chunk_indices=chunk_indices,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_exp2=True,
            backward_mode="save",
        )
        gk, aqk, akk, w, u, qg, kg, qg_scaled = prep[:8]
        q_hat, k_hat, q_rstd, k_rstd, beta_eff = prep[8:13]
        # On initial checkpoint evaluation, the last packed sequence can
        # finish before the incoming state for the first sequence is ready.
        scan = (kg, w, u, gk)
        if packed:
            scan = tuple(t.unsqueeze(0) for t in scan)
        advance = (
            KDA_CP_WAVE_H
            and replay is not None
            and cursor is None
            and _cp_h_supported(scan, cu_seqlens_host, chunk_indices)
        )
        if state_req is not None and not advance:
            state_req.wait()
        if packed:
            # A packed shard carries one state per segment. The incoming state belongs to the
            # first segment (the one continuing from the previous rank); every other segment
            # starts from zero. The scan kernels want rank-4 token tensors in this layout.
            segments = len(cu_seqlens_host) - 1
            if need_state_in or need_state_out:
                state_in = q.new_zeros(
                    (segments, num_heads, key_dim, value_dim), dtype=torch.float32
                )
                if h_in is not None and not advance:
                    state_in[0] = h_in[0]
        if advance:

            def send_last(value):
                return _isend_state(sp_group, sp_rank + 1, value, torch.float32)

            h, v_new, final_state, send_req = _cp_advance_h(
                scan,
                cu_seqlens_host,
                state_in,
                h_in,
                state_req,
                send_last,
            )
        else:
            kg_scan, w_scan, u_scan, gk_scan = scan
            h, v_new, final_state = npu_chunk_gated_delta_rule_fwd_h(
                kg_scan,
                w_scan,
                u_scan,
                gk=gk_scan,
                initial_state=state_in,
                output_final_state=need_state_out,
                cu_seqlens=cu_seqlens_host,
                chunk_indices=chunk_indices,
            )
        if packed and final_state is not None:
            # Only the last segment continues past this shard.
            final_state = final_state[-1:]
        if send_req is None and need_state_out and KDA_CP_ASYNC and KDA_CP_EARLY_SEND:
            send_req = _isend_state(sp_group, sp_rank + 1, final_state, torch.float32)
        if replay is not None and cursor is None:
            # An isolated copy avoids retaining storage for every packed state.
            states.append((key, final_state.detach().to(dtype=torch.float32, copy=True)))
        if packed:
            v_new = v_new.squeeze(0)
        output = npu_chunk_kda_fwd_finalize(
            qg_scaled,
            aqk,
            v_new,
            h,
            output_layout=output_layout,
            cu_seqlens=cu_seqlens_host,
            chunk_indices=chunk_indices,
        )
        if packed:
            # Saved tensors drop the batch dim: the backward wants [Nc, H, K, V] and rank-3 NTD.
            h = h.squeeze(0)
        if need_state_out:
            if KDA_CP_ASYNC:
                if send_req is None:
                    send_req = _isend_state(sp_group, sp_rank + 1, final_state, torch.float32)
            else:
                _send_state(sp_group, sp_rank + 1, final_state, torch.float32)
        ctx.save_for_backward(
            q_hat,
            k_hat,
            v,
            g,
            beta_eff,
            A_log,
            dt_bias,
            gk,
            aqk,
            akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
            state_in,
        )
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.cu_seqlens = cu_seqlens_host
        ctx.chunk_indices = chunk_indices
        ctx.flags = (need_state_in, need_state_out)
        ctx.comm = (sp_group, sp_rank)
        ctx.set_materialize_grads(False)
        if send_req is not None:
            send_req.wait()
        if packed:
            output = output.unsqueeze(0)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        from itertools import pairwise

        from fla_npu.ops.ascendc import (
            npu_chunk_gated_delta_rule_bwd_dhu,
            npu_chunk_kda_bwd_finalize,
            npu_chunk_kda_bwd_prepare,
        )

        (
            q,
            k,
            v,
            g,
            beta,
            A_log,
            dt_bias,
            gk,
            aqk,
            akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
            state_in,
        ) = ctx.saved_tensors
        need_state_in, need_state_out = ctx.flags
        sp_group, sp_rank = ctx.comm
        packed = ctx.cu_seqlens is not None
        if packed:
            grad_output = grad_output.squeeze(0)
        token_axis = 0 if packed else 1
        grad_output = grad_output.transpose(token_axis, token_axis + 1).contiguous()

        cu, indices = ctx.cu_seqlens, ctx.chunk_indices
        if packed and any(left == right for left, right in pairwise(cu)):
            cu = [cu[0]] + [right for left, right in pairwise(cu) if right > left]
            from torchturbo.ops.providers.npu.kda import _chunk_indices

            indices = _chunk_indices(cu)
        layout = "NTD" if packed else "BNSD"

        dht = None
        dht_req = None
        if need_state_out:
            num_seq = 1 if packed else q.shape[0]
            if KDA_CP_ASYNC:
                dht, dht_req = _irecv_state(
                    sp_group,
                    sp_rank + 1,
                    (num_seq, q.shape[-3], q.shape[-1], v.shape[-1]),
                    q.dtype,
                    q.device,
                )
            else:
                dht = _recv_state(
                    sp_group,
                    sp_rank + 1,
                    (num_seq, q.shape[-3], q.shape[-1], v.shape[-1]),
                    q.dtype,
                    q.device,
                )

        d_aqk, dv_local, dq_raw = npu_chunk_kda_bwd_prepare(
            aqk,
            v_new,
            grad_output,
            h,
            scale=ctx.scale,
            layout=layout,
            chunk_size=64,
            cu_seqlens=cu,
            chunk_indices=indices,
        )
        # Dhu requires rank-4 token tensors even for a packed sequence.
        scan_inputs = (qg, kg, w, grad_output, dv_local, gk)
        if packed:
            scan_inputs = tuple(t.unsqueeze(0) for t in scan_inputs)
        early = (
            KDA_CP_BOUNDARY_GRAD
            and KDA_CP_ASYNC
            and KDA_CP_EARLY_SEND
            and packed
            and (need_state_in or need_state_out)
            and _cp_dhu_supported(scan_inputs, cu, indices, dht)
        )
        if dht_req is not None and not early:
            dht_req.wait()
        dh0_req = None
        if early:

            def send_first(value):
                return _isend_state(sp_group, sp_rank - 1, value, q.dtype)

            dh, dh0, dv_scan, _, dh0_req = _cp_dhu_wave(
                scan_inputs,
                cu,
                len(indices) // 2,
                ctx.scale,
                dht,
                send_first if need_state_in else None,
                dht_req,
                need_state_in,
            )
        else:
            qg_scan, kg_scan, w_scan, do_scan, dv_local_scan, gk_scan = scan_inputs
            h0 = state_in.to(q.dtype) if state_in is not None else None
            if packed and need_state_out:
                # Mirror of the forward: the downstream gradient belongs to the last segment only.
                if h0 is None:
                    h0 = torch.zeros(
                        (len(cu) - 1, q.shape[-3], q.shape[-1], v.shape[-1]),
                        dtype=q.dtype,
                        device=q.device,
                    )
                dht_full = torch.zeros_like(h0)
                dht_full[-1] = dht[0].to(q.dtype)
                dht = dht_full
            dh, dh0, dv_scan = npu_chunk_gated_delta_rule_bwd_dhu(
                qg_scan,
                kg_scan,
                w_scan,
                do_scan,
                dv_local_scan,
                ctx.scale,
                64,
                gK=gk_scan,
                h0=h0,
                dht=dht,
                cu_seqlens=cu,
                chunk_indices=indices,
                use_exp2=True,
            )
        if packed:
            dh, dv_scan = dh.squeeze(0), dv_scan.squeeze(0)
            if need_state_in:
                # Only the first segment's initial-state gradient goes upstream.
                dh0 = dh0[:1]
        if need_state_in and not early:
            if KDA_CP_ASYNC:
                dh0_req = _isend_state(sp_group, sp_rank - 1, dh0, q.dtype)
            else:
                _send_state(sp_group, sp_rank - 1, dh0, q.dtype)

        if dt_bias is None:
            bias = torch.zeros((q.size(-3), q.size(-1)), dtype=torch.float32, device=q.device)
        else:
            bias = dt_bias.reshape(q.size(-3), q.size(-1))
        finalize = npu_chunk_kda_bwd_finalize
        if packed and KDA_CP_FAST_FINALIZE:
            finalize = _cp_finalize_or_default
        dq, dk, dv, dbeta, dg, dA, dbias = finalize(
            q,
            k,
            v,
            gk,
            g,
            beta.float(),
            A_log,
            bias,
            akk,
            v_new,
            h,
            dh,
            dv_scan,
            d_aqk,
            dq_raw,
            scale=ctx.scale,
            lower_bound=ctx.lower_bound,
            chunk_size=64,
            safe_gate=True,
            use_gate_in_kernel=True,
            use_exp2=True,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            cu_seqlens=cu,
            chunk_indices=indices,
            output_layout=layout,
            use_beta_sigmoid_in_kernel=True,
        )
        dbias = None if dt_bias is None else dbias.reshape_as(dt_bias)
        # Finalize returns head-major gradients; gate and beta are token-major.
        dg = dg.transpose(token_axis, token_axis + 1)
        dbeta = dbeta.transpose(token_axis, token_axis + 1)
        if packed:
            dg, dbeta = dg.unsqueeze(0), dbeta.unsqueeze(0)
        if dh0_req is not None:
            dh0_req.wait()
        return (
            dq,
            dk,
            dv,
            dg.to(ctx.g_dtype),
            dbeta.to(ctx.beta_dtype),
            dA,
            dbias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def kda_cp_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    scale: float | None,
    lower_bound: float | None,
    cu_seqlens: torch.Tensor | None,
    sp_group: dist.ProcessGroup,
    sp_rank: int,
    sp_size: int,
    cu_seqlens_host: list[int] | None = None,
    cu_seqlens_global_host: list[int] | None = None,
) -> torch.Tensor:
    """CP KDA on local [B,T,C] shards; returns the local token-major output.

    ``cu_seqlens`` describes the LOCAL shard (last entry == local token count).
    ``cu_seqlens_global_host`` are the boundaries of the whole packed sequence:
    whether a recurrent state crosses a rank boundary is decided on those, not on
    the clipped ones, so both neighbours agree at an exact sequence boundary.
    """
    packed = cu_seqlens is not None
    cu_host = indices = None
    if packed:
        if cu_seqlens_host is None:
            from torchturbo.ops.providers.npu.kda import _prepare_kda_metadata

            cu_seqlens_host, indices = _prepare_kda_metadata(cu_seqlens, cu_seqlens._version)
        cu_host = cu_seqlens_host
        if indices is None:
            from torchturbo.ops.providers.npu.kda import _chunk_indices

            indices = _chunk_indices(cu_host)
    local_tokens = q.shape[1]
    need_in, need_out = _shard_state_flags(
        cu_seqlens_global_host if cu_seqlens_global_host is not None else cu_host,
        sp_rank,
        sp_size,
        local_tokens,
    )
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if lower_bound is None:
        lower_bound = -5.0
    inputs = []
    for tensor in (q, k, v):
        tensor = tensor.transpose(1, 2)
        if packed:
            tensor = tensor.squeeze(0)
        inputs.append(tensor.contiguous())
    if A_log is not None:
        A_log = A_log.float()
    if dt_bias is not None:
        dt_bias = dt_bias.float()
    return ChunkKDACPFunction.apply(
        *inputs,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        cu_host,
        indices,
        need_in,
        need_out,
        sp_group,
        sp_rank,
    )
