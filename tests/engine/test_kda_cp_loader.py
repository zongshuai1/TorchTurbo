"""CPU checks for the opt-in ordered CP reader, including worker cleanup."""

import multiprocessing
import threading
from types import SimpleNamespace

import pytest
import torch

from torchturbo.engine.config import EngineConfig
from torchturbo.engine.core import (
    DPBlockDistributedSampler,
    EpochDrivenDataLoader,
    TorchTurboEngine,
    _KdaPackedLoader,
)


class _Records:
    def __init__(self, fail=False):
        self.fail = fail

    def __len__(self):
        return 17

    def __getitem__(self, index):
        if self.fail and index == 2:
            raise ValueError("bad pack")
        return index


def _loader(kind, workers=0, fail=False):
    records = _Records(fail)
    sampler = DPBlockDistributedSampler(
        records,
        num_replicas=4,
        rank=0,
        dp_size=1,
        dp_rank=0,
        rank_block=4,
        shuffle=not fail,
        seed=103,
        drop_last=True,
    )
    return kind(
        records,
        batch_size=1,
        sampler=sampler,
        num_workers=workers,
        pin_memory=False,
        prefetch_factor=1 if workers else None,
    )


@pytest.fixture
def cpu_reader(monkeypatch):
    # Only replace device selection. The sampler, loader and worker are real.
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_device=lambda: 0, set_device=lambda d: None),
        raising=False,
    )


@pytest.mark.parametrize("workers", [0, 1])
def test_order_and_cleanup(cpu_reader, workers):
    before = {p.pid for p in multiprocessing.active_children()}
    regular = _loader(EpochDrivenDataLoader)
    ordered = _loader(_KdaPackedLoader, workers)
    for epoch in range(2):
        regular.set_epoch(epoch)
        ordered.set_epoch(epoch)
        assert [v.item() for v in regular] == [v.item() for v in ordered]

    iterator = iter(ordered)
    next(iterator)
    iterator.close()
    with pytest.raises(ValueError, match="bad pack"):
        list(_loader(_KdaPackedLoader, workers, fail=True))
    assert not any(t.name.startswith("kda_cp_reader") for t in threading.enumerate())
    assert {p.pid for p in multiprocessing.active_children()} <= before


def test_reader_selection(monkeypatch):
    cfg = EngineConfig.from_dict(
        {
            "kda_sp_mode": "cp",
            "kda_cp_backend": "ascendc",
            "gbs": 8,
            "kda_cp_pack_ahead": True,
            "kda_cp_pack_worker": True,
        }
    )
    engine = object.__new__(TorchTurboEngine)
    engine.config = cfg
    monkeypatch.setattr(engine, "get_dp_info", lambda: {"dp_size": 2, "dp_rank": 0})
    monkeypatch.setattr(engine, "get_sp_info", lambda: {"sp_size": 2})
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    dataset = type(
        "PackingDataset", (_Records,), {"__module__": "swift.dataset.packing", "strict": True}
    )()
    loader = engine.create_dataloader(dataset, batch_size=1)
    assert type(loader) is _KdaPackedLoader
    assert loader.num_workers == loader.prefetch_factor == 1
    assert engine.create_dataloader(dataset, batch_size=1, pin_memory=False).num_workers == 0
    assert (
        type(engine.create_dataloader(dataset, batch_size=1, num_workers=2))
        is EpochDrivenDataLoader
    )
    dataset.strict = False
    assert type(engine.create_dataloader(dataset, batch_size=1)) is EpochDrivenDataLoader
    dataset.strict = True
    cfg.kda_cp_pack_ahead = False
    assert type(engine.create_dataloader(dataset, batch_size=1)) is EpochDrivenDataLoader
