"""Optional A3 kernels for packed BF16 KDA. Load the shared objects on first use."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


def _load_library(name: str) -> ctypes.CDLL:
    try:
        return ctypes.CDLL(str(Path(__file__).with_name(name)))
    except OSError as exc:
        raise RuntimeError(
            f"Cannot load {name}. Build the optional A3 libraries with "
            "scripts/npu/kda_cp/build.py before enabling this KDA CP setting."
        ) from exc


@lru_cache(maxsize=1)
def _cp_h_lib():
    f = _load_library("libkcp_advance.so")
    v = ctypes.c_void_p
    f.cp_advance.argtypes = [v, ctypes.POINTER(v)] + [ctypes.c_int] * 3
    return f


@lru_cache(maxsize=32)
def _cp_h_plan(cu, device, sid):
    starts = []
    total = 0
    for a, b in zip(cu, cu[1:]):
        starts.append([a, b - a, total])
        total += (b - a + 63) // 64
    return torch.tensor([v + [total] for v in starts], dtype=torch.int64, device=device), total


def _cp_h_supported(xs, cu, indices):
    k = xs[0]
    if (
        k.device.type != "npu"
        or k.dtype != torch.bfloat16
        or k.ndim != 4
        or k.shape[:2] != (1, 32)
        or k.shape[-1] != 128
        or not 3 <= len(cu) <= 4097
        or cu[0] != 0
        or cu[-1] != k.shape[2]
        or xs[3].dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    if any(
        x.device != k.device
        or x.shape != k.shape
        or not x.is_contiguous()
        or (i < 3 and x.dtype != k.dtype)
        for i, x in enumerate(xs)
    ):
        return False
    from torchturbo.ops.providers.npu.kda import _chunk_indices

    return all(a < b for a, b in zip(cu, cu[1:])) and list(indices) == _chunk_indices(cu)


def _cp_advance_h(xs, cu, initial, incoming, recv, on_ready):
    k = xs[0]
    n = len(cu) - 1
    stream = torch.npu.current_stream(k.device).npu_stream
    lib = _cp_h_lib()
    plan, chunks = _cp_h_plan(tuple(cu), k.device, stream)
    h = k.new_empty((1, chunks, 32, 128, 128))
    vnew = torch.empty_like(k)
    state = torch.empty_like(initial)
    scratch = k.new_empty((24 * 1024 * 1024,))
    args = (ctypes.c_void_p * 10)(
        *(x.data_ptr() for x in (*xs, initial, plan, h, vnew, state, scratch))
    )

    # Offsets are in bytes. Each segment has one FP32 state and four plan entries.
    def launch(start, count):
        args[4] = initial.data_ptr() + start * initial.stride(0) * initial.element_size()
        args[5] = plan.data_ptr() + start * 32
        args[8] = state.data_ptr() + start * initial.stride(0) * initial.element_size()
        rc = lib.cp_advance(stream, args, k.shape[2], count, xs[3].element_size())
        if rc:
            raise RuntimeError(f"CP forward state enqueue failed {rc}")

    launch(n - 1, 1)
    req = on_ready(state[-1:])
    if recv is not None:
        recv.wait()
        initial[0] = incoming[0]
    launch(0, n - 1)
    return h, vnew, state, req


@lru_cache(maxsize=1)
def _cp_dhu_library():
    lib = _load_library("libkcp_wave.so")
    void = ctypes.c_void_p
    lib.kcp_dhu.argtypes = (
        [void, ctypes.POINTER(void)] + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_int]
    )
    lib.kcp_wait.argtypes = [void, void]
    return lib


@lru_cache(maxsize=16)
def _cp_dhu_send_stream(device, stream_id):
    return torch.npu.Stream(device=device)


def _cp_dhu_supported(xs, cu, idx, tail):
    q = xs[0]
    if (
        q.device.type != "npu"
        or q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape[:2] != (1, 32)
        or q.shape[3] != 128
        or xs[5].dtype not in (torch.float32, torch.bfloat16)
        or len(cu) < 3
        or cu[0] != 0
        or cu[-1] != q.shape[2]
    ):
        return False
    if any(
        t.shape != q.shape
        or t.device != q.device
        or not t.is_contiguous()
        or (i != 5 and t.dtype != q.dtype)
        for i, t in enumerate(xs)
    ):
        return False
    if tail is not None and (
        tail.shape != (1, 32, 128, 128)
        or not tail.is_contiguous()
        or tail.dtype != q.dtype
        or tail.device != q.device
    ):
        return False
    from torchturbo.ops.providers.npu.kda import _chunk_indices

    return all(a < b for a, b in zip(cu, cu[1:])) and list(idx) == _chunk_indices(cu)


@lru_cache(maxsize=32)
def _cp_wave_plan(cu, device, sid, receive):
    # Assign groups of eight AICs. Keep the outgoing segment at the front.
    # A short suffix finishes all remaining tokens after receiving the last state.
    n = len(cu) - 1
    cut = max(1, ((n - 1) // 3) * 3) if receive else n
    chunks = 0
    plan = []
    for lo, hi in ((0, cut), (cut, n)):
        if lo == hi:
            continue
        rows = []
        for i in range(lo, hi):
            count = (cu[i + 1] - cu[i] + 63) // 64
            rows.append((count, cu[i], cu[i + 1], chunks, i - lo))
            chunks += count
        lanes = min(3, hi - lo)
        # Fixed cardinalities preserve cyclic assignment in both cube and vector.
        queues = [[] for _ in range(lanes)]
        loads = [0] * lanes
        capacity = [(len(rows) + lanes - 1 - j) // lanes for j in range(lanes)]
        for row in [rows[0]] + sorted(rows[1:], reverse=True):
            j = min(
                (j for j in range(lanes) if len(queues[j]) < capacity[j]), key=loads.__getitem__
            )
            queues[j].append(row[1:])
            loads[j] += row[0]
        for i in range(len(rows)):
            plan.append(queues[i % lanes][i // lanes])
    return torch.tensor(plan, device=device, dtype=torch.int64), cut, chunks


def _cp_dhu_wave(xs, cu, chunks, scale, tail, on_ready=None, recv=None, send=True):
    q = xs[0]
    lib = _cp_dhu_library()
    stream = torch.npu.current_stream(q.device)
    sid = stream.npu_stream
    n = len(cu) - 1
    plan, cut, expected = _cp_wave_plan(tuple(cu), q.device, sid, tail is not None)
    if chunks != expected:
        raise ValueError("CP chunk count mismatch")
    dh = q.new_empty((1, chunks, 32, 128, 128))
    dv = torch.empty_like(q)
    scratch = q.new_empty((min(24, 8 * max(cut, n - cut)) * 8 * 81920,))
    first = out = signal = req = None
    if send:
        out = q.new_empty((524288 + 16,))
        signal = out[524288:].view(torch.int32)
        signal.zero_()
        first = out[:524288].view(1, 32, 128, 128)
    # Only the second range can dereference tail. Both use absolute token and chunk offsets.
    args = (ctypes.c_void_p * 12)(
        *(t.data_ptr() if t is not None else 0 for t in (*xs, None, plan, dh, out, dv, scratch))
    )
    if on_ready is not None:
        side = _cp_dhu_send_stream(q.device, sid)
        side.wait_stream(stream)

    def enqueue(count):
        rc = lib.kcp_dhu(
            sid, args, q.shape[2], count, chunks, xs[5].element_size(), scale, min(24, 8 * count)
        )
        if rc:
            raise RuntimeError(f"CP Dhu enqueue failed {rc}")

    enqueue(cut)
    if on_ready is not None:
        with torch.npu.stream(side):
            rc = lib.kcp_wait(side.npu_stream, signal.data_ptr())
            if rc:
                raise RuntimeError(f"CP Dhu notification failed {rc}")
            out.record_stream(side)
            req = on_ready(first)
    if cut < n:
        args[6] = tail.data_ptr()
        args[7] = plan.data_ptr() + 32 * cut
        args[9] = 0
        if recv is not None:
            recv.wait()
        enqueue(n - cut)
    return dh, first, dv, signal, req


@lru_cache(maxsize=1)
def _cp_edges_lib():
    f = _load_library("libkcp_edges.so")
    ptr = ctypes.c_void_p
    f.cp_edges.argtypes = [ptr, ctypes.POINTER(ptr), ctypes.c_int, ctypes.c_int]
    return f


def _cp_edges(contexts, saved, dys, cu):
    # Only the first nonempty packed sequence's ds is transmitted. No downstream
    # state contributes to it when a different sequence ends the shard.
    if len(contexts) != 3 or len(cu) < 3 or cu[0] != 0 or cu[1] <= 0 or cu[-1] > 32768:
        return None
    if any(
        c.activation_mode != 1
        or not c.has_initial_state
        or c.state_layout != "NDW"
        or c.head_num != 32
        or not c.is_varlen
        for c in contexts
    ):
        return None
    tokens = cu[-1]
    y = tuple(saved[c.start + 2] for c in contexts)
    w = tuple(saved[c.start + 1] for c in contexts)
    if (
        any(x.shape != (1, tokens, 4096) for x in dys)
        or any(x.shape != (1, 32, tokens, 128) for x in y)
        or any(x.shape != (4, 4096) for x in w)
    ):
        return None
    args = (*dys, *y, *w)
    if y[0].device.type != "npu" or any(
        x.dtype != torch.bfloat16 or not x.is_contiguous() or x.device != y[0].device for x in args
    ):
        return None
    rows = y[0].new_empty((3, 4, 4096))
    ptrs = (ctypes.c_void_p * 10)(*(v.data_ptr() for v in (*args, rows)))
    rc = _cp_edges_lib().cp_edges(
        torch.npu.current_stream(y[0].device).npu_stream, ptrs, tokens, min(cu[1], 3)
    )
    if rc:
        raise RuntimeError(f"QKV state gradient launch error {rc}")
    return rows.transpose(1, 2).contiguous()


@lru_cache(maxsize=1)
def _cp_finalize_library():
    lib = _load_library("libkcp_final.so")
    ptr = ctypes.c_void_p
    lib.cp_final_enqueue.argtypes = [
        ptr,
        ctypes.POINTER(ptr),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
    ]
    return lib


@lru_cache(maxsize=32)
def _cp_finalize_plan(cu, idx, device, stream_id):
    from torchturbo.ops.providers.npu.kda import _chunk_indices

    if cu[0] != 0 or any(a >= b for a, b in zip(cu, cu[1:])) or list(idx) != _chunk_indices(cu):
        return None
    # The metadata and all uses are on the same stream.
    buf = torch.tensor(cu + idx, device="cpu", dtype=torch.int64, pin_memory=True)
    return buf.to(device, non_blocking=True)


def _cp_finalize(*xs, **kw):
    # Specialized for packed BF16 NTD inputs with the fused gate, beta and QK norm.
    q = xs[0]
    if (
        len(xs) != 15
        or q.device.type != "npu"
        or q.ndim != 3
        or q.shape[0] != 32
        or q.shape[2] != 128
        or not 64 <= q.shape[1] <= 4096
        or kw["output_layout"] != "NTD"
        or kw["chunk_size"] != 64
        or kw["q_rstd"] is None
        or kw["k_rstd"] is None
        or not all(
            kw[key]
            for key in ("safe_gate", "use_exp2", "use_gate_in_kernel", "use_beta_sigmoid_in_kernel")
        )
    ):
        return None
    cu, idx = kw["cu_seqlens"], kw["chunk_indices"]
    t = q.size(1)
    if not cu or cu[-1] != t or not idx or len(idx) % 2:
        return None
    nc = len(idx) // 2
    data = (*xs, kw["q_rstd"], kw["k_rstd"])
    nt = (32, t)
    full, band = (*nt, 128), (*nt, 64)
    state = (nc, 32, 128, 128)
    shapes = (
        full,
        full,
        full,
        full,
        full,
        nt,
        (32,),
        (32, 128),
        band,
        full,
        state,
        state,
        full,
        band,
        full,
        nt,
        nt,
    )
    for i, (v, shape) in enumerate(zip(data, shapes)):
        expected = torch.float32 if i in (3, 5, 6, 7, 13, 14, 15, 16) else torch.bfloat16
        if (
            v is None
            or v.device != q.device
            or v.dtype != expected
            or v.shape != shape
            or not v.is_contiguous()
        ):
            return None
    sid = torch.npu.current_stream(q.device).npu_stream
    meta = _cp_finalize_plan(tuple(cu), tuple(idx), q.device, sid)
    if meta is None:
        return None
    # The consumers operate on TND. Return head-major views for the autograd ABI.
    out = tuple(q.new_empty((t, 32, 128)) for _ in range(3)) + (
        xs[5].new_empty((t, 32)),
        q.new_empty((t, 32, 128)),
        torch.empty_like(xs[6]),
        torch.empty_like(xs[7]),
    )
    ws = q.new_empty((24 * 1024 * 1024 + nc * 32 * 136 * 2,))
    ptrs = (ctypes.c_void_p * 27)(
        *(v.data_ptr() for v in data),
        meta.data_ptr(),
        meta.data_ptr() + 8 * len(cu),
        *(v.data_ptr() for v in out),
        ws.data_ptr(),
    )
    status = _cp_finalize_library().cp_final_enqueue(
        sid, ptrs, t, nc, 12, kw["scale"], kw["lower_bound"]
    )
    if status:
        raise RuntimeError(f"KDA CP Finalize enqueue failed {status}")
    return tuple(x.transpose(0, 1) for x in out[:5]) + out[5:]


def _cp_finalize_or_default(*xs, **kw):
    out = _cp_finalize(*xs, **kw)
    if out is not None:
        return out
    from fla_npu.ops.ascendc import npu_chunk_kda_bwd_finalize

    return npu_chunk_kda_bwd_finalize(*xs, **kw)
