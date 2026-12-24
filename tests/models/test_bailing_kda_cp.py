"""CPU tests of packed metadata and CP scheduling, independent of AscendC."""

import sys
from types import SimpleNamespace

import pytest
import torch

from torchturbo.models.bailing_hybrid import _kda_cp_a3 as a3
from torchturbo.models.bailing_hybrid import attention
from torchturbo.models.bailing_hybrid import kda_cp_npu as cp


def test_global_flags_and_local_offsets(monkeypatch):
    monkeypatch.setattr(attention, "_KDA_CP_CACHE_OFFSETS", True)
    cu = torch.tensor([0, 3, 8, 10], dtype=torch.int32)
    packed, offsets = attention._cp_metadata(cu, 12)
    assert offsets == [0, 3, 8, 10, 12]
    assert not packed.chunk_indices
    assert attention._cp_metadata(cu.view(-1), 12)[0] is packed
    assert [cp._shard_state_flags(offsets, i, 3, 4) for i in range(3)] == [
        (False, True),
        (True, False),
        (False, False),
    ]
    for rank, expected in enumerate(([0, 3, 4], [0, 4], [0, 2, 4])):
        x, host = attention._local_shard_cu_cached(packed, offsets, rank, 4, cu.device)
        assert x.tolist() == host == expected
        assert attention._local_shard_cu_cached(packed, offsets, rank, 4, cu.device)[0] is x

    cu[1] = 4
    next_pack, offsets = attention._cp_metadata(cu, 12)
    assert next_pack is not packed
    assert cp._shard_state_flags(offsets, 1, 3, 4) == (False, False)
    assert attention._cp_metadata(cu, 10)[1] == [0, 4, 8, 10]
    with torch.inference_mode():
        assert attention._cp_metadata(cu.clone(), 12)[1] == [0, 4, 8, 10, 12]


def test_qkv_short_final_segment_and_group_ranks(monkeypatch):
    group = object()
    sent = []
    monkeypatch.setattr(cp.dist, "get_global_rank", lambda g, rank: 10 + rank)
    monkeypatch.setattr(cp.dist, "isend", lambda payload, dst, group: sent.append((dst, payload)))
    xs = tuple(torch.full((1, 5, 2), i) for i in (1, 2, 3))
    weights = (torch.empty(2, 4),) * 3
    cp._QKVConvCPComm(xs, weights, False, True, group, 1, (torch.tensor([0, 4, 5]), [0, 4, 5]))
    assert [dst for dst, _ in sent] == [12] * 3
    for i, (_, payload) in enumerate(sent, 1):
        assert payload.tolist() == [[[0, 0, 0, i]] * 2]
        assert (xs[i - 1] == i).all()


@pytest.mark.parametrize("receive", [True, False])
@pytest.mark.parametrize("num_segments", [2, 3, 4, 7, 32])
def test_backward_plan_preserves_packed_offsets(receive, num_segments):
    cu = [0]
    offsets = {}
    chunks = 0
    for i in range(num_segments):
        size = (1, 129, 64, 65)[i % 4]
        offsets[cu[-1]] = chunks
        chunks += (size + 63) // 64
        cu.append(cu[-1] + size)
    plan, cut, actual = a3._cp_wave_plan(tuple(cu), torch.device("cpu"), 0, receive)
    assert actual == chunks
    assert plan[0, 0].item() == 0
    assert (cut < num_segments) == receive
    rows = plan.tolist()
    assert sorted(row[0] for row in rows) == cu[:-1]
    for pos, (start, end, base, index) in enumerate(rows):
        sequence = index if pos < cut else index + cut
        assert [start, end, base] == [cu[sequence], cu[sequence + 1], offsets[start]]
        if receive and pos < cut:
            assert end < cu[-1]


def test_packed_communication_order_and_replay(monkeypatch):
    """Simulate a middle rank with different incoming and outgoing sequences."""
    events = []
    group = object()
    monkeypatch.setattr(cp, "KDA_CP_ASYNC", True)
    monkeypatch.setattr(cp, "KDA_CP_EARLY_SEND", True)
    monkeypatch.setattr(cp.dist, "get_global_rank", lambda g, rank: 8 + rank)

    def recv(buf, src, group):
        events.append(("recv", src))

        def wait():
            events.append(("wait", src))
            buf.fill_(src)

        return SimpleNamespace(wait=wait)

    def send(buf, dst, group):
        assert buf.shape == (1, 2, 3, 3)
        events.append(("send", dst, int(buf[0, 0, 0, 0])))
        return SimpleNamespace(wait=lambda: events.append(("sent", dst)))

    monkeypatch.setattr(cp.dist, "irecv", recv)
    monkeypatch.setattr(cp.dist, "isend", send)

    def prepare(q, k, v, g, beta, *args, **kwargs):
        events.append("prepare")
        assert kwargs["cu_seqlens"] == [0, 1, 4]
        assert kwargs["chunk_indices"] == [0, 0, 1, 0]
        return g, q, q, q, v, q, k, q, q, k, beta, beta, beta

    def scan(kg, w, u, *, initial_state, **kwargs):
        events.append("scan")
        assert (initial_state[0] == 8).all() and (initial_state[1] == 0).all()
        final = torch.zeros_like(initial_state)
        final[1] = u[0, 0, 0, 0]
        return initial_state.unsqueeze(0), u, final

    def output(q, aqk, v, h, **kwargs):
        events.append("output")
        return v.transpose(0, 1)

    def grad_prepare(aqk, v, do, h, **kwargs):
        events.append("grad_prepare")
        return aqk, v, do

    def grad_scan(qg, kg, w, do, dv, *args, h0, dht, **kwargs):
        events.append("grad_scan")
        assert (dht[0] == 0).all() and (dht[1] == 10).all()
        return h0.unsqueeze(0), h0, dv

    def grad_output(q, k, v, gk, g, beta, *args, **kwargs):
        events.append("grad_output")
        return q, k, v, beta, g, None, None

    kernels = SimpleNamespace(
        npu_chunk_kda_fwd_prepare=prepare,
        npu_chunk_gated_delta_rule_fwd_h=scan,
        npu_chunk_kda_fwd_finalize=output,
        npu_chunk_kda_bwd_prepare=grad_prepare,
        npu_chunk_gated_delta_rule_bwd_dhu=grad_scan,
        npu_chunk_kda_bwd_finalize=grad_output,
    )
    monkeypatch.setitem(sys.modules, "fla_npu.ops.ascendc", kernels)

    def run(x):
        return cp.kda_cp_core(
            x,
            x,
            x,
            x,
            x[..., 0],
            A_log=None,
            dt_bias=None,
            scale=None,
            lower_bound=None,
            cu_seqlens=torch.tensor([0, 1, 4]),
            cu_seqlens_host=[0, 1, 4],
            cu_seqlens_global_host=[0, 5, 12],
            sp_group=group,
            sp_rank=1,
            sp_size=3,
        )

    x = torch.full((1, 4, 2, 3), 7.0, requires_grad=True)
    checkpoint = cp.with_kda_replay_state(run)
    other = cp.with_kda_replay_state(run)
    with torch.no_grad():
        checkpoint(x)
        assert events == [
            ("recv", 8),
            "prepare",
            ("wait", 8),
            "scan",
            ("send", 10, 7),
            "output",
            ("sent", 10),
        ]
        other(x + 2)
    events.clear()
    y = checkpoint(x)
    assert events == [
        ("recv", 8),
        ("send", 10, 7),
        "prepare",
        ("wait", 8),
        "scan",
        "output",
        ("sent", 10),
    ]
    assert cp._KDA_REPLAY.get() is None
    events.clear()
    y.sum().backward()
    assert events == [
        ("recv", 10),
        "grad_prepare",
        ("wait", 10),
        "grad_scan",
        ("send", 8, 8),
        "grad_output",
        ("sent", 8),
    ]


def test_async_send_retains_converted_wire_tensor(monkeypatch):
    import weakref

    def send(buf, dst, group):
        ref = weakref.ref(buf)

        def wait():
            assert ref() is not None
            assert ref().is_contiguous()
            assert ref().dtype == torch.float32

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(cp.dist, "isend", send)
    x = torch.ones((2, 4), dtype=torch.bfloat16)
    pending = cp._isend_state(None, 1, x.T, torch.float32)
    pending.wait()


def test_parallel_conv_matches_local_gradients(monkeypatch):
    import torchturbo.ops as turbo_ops

    def conv(x, weight, bias, cu_seqlens, **kwargs):
        assert cu_seqlens.tolist() == [0, 2, 5]
        return x * weight[:, 0] + bias, None

    monkeypatch.setattr(turbo_ops, "ops", SimpleNamespace(causal_conv1d=conv))
    monkeypatch.setattr(cp, "KDA_CP_REUSE_CONV", False)
    cu = [0, 2, 5]
    xs = tuple(torch.randn(1, 5, 3, requires_grad=True) for _ in range(3))
    weights = tuple(torch.randn(3, 4, requires_grad=True) for _ in range(3))
    biases = tuple(torch.randn(3, requires_grad=True) for _ in range(3))
    ys = cp.QKVCausalConv1dCPFunction.apply(
        *xs, *weights, *biases, None, False, False, None, 0, (torch.tensor(cu), cu)
    )
    sum(y.sum() for y in ys).backward()
    for x, w, b in zip(xs, weights, biases):
        torch.testing.assert_close(x.grad, w[:, 0].expand_as(x))
        torch.testing.assert_close(w.grad[:, 0], x.detach().sum((0, 1)))
        assert not w.grad[:, 1:].any()
        assert (b.grad == 5).all()
