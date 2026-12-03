"""A batch sampler whose consumed cursor can be checkpointed exactly."""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Optional, Sized, Union

import math
import torch
from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler[List[int]]):
    """Deterministic shuffled batches with an explicit consumed-batch cursor.

    Call ``mark_consumed()`` only after the corresponding optimizer step commits.
    The saved cursor tracks consumed, rather than merely prefetched, batches; on
    resume any dispatched-but-uncommitted worker batches are replayed.
    """

    STATE_VERSION = 1

    def __init__(
        self,
        data_source_or_size: Union[Sized, int],
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ):
        size = (
            int(data_source_or_size)
            if isinstance(data_source_or_size, int)
            else len(data_source_or_size)
        )
        if size < 0:
            raise ValueError("dataset size must be non-negative")
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset_size = size
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.generator = torch.Generator()
        self.generator.manual_seed(self.seed)
        self.epoch = -1
        self._order: Optional[torch.Tensor] = None
        self._consumed_batches = 0
        self._dispatched_batches = 0

    def __len__(self) -> int:
        if self.drop_last:
            return self.dataset_size // self.batch_size
        return int(math.ceil(self.dataset_size / self.batch_size)) if self.dataset_size else 0

    @property
    def consumed_batches(self) -> int:
        return self._consumed_batches

    @property
    def remaining_batches(self) -> int:
        return len(self) - self._consumed_batches

    def _start_new_epoch(self) -> None:
        self.epoch += 1
        if self.shuffle:
            self._order = torch.randperm(self.dataset_size, generator=self.generator)
        else:
            self._order = torch.arange(self.dataset_size, dtype=torch.int64)
        self._consumed_batches = 0
        self._dispatched_batches = 0

    def _ensure_epoch(self) -> None:
        if self._order is None or self._consumed_batches >= len(self):
            self._start_new_epoch()

    def __iter__(self) -> Iterator[List[int]]:
        self._ensure_epoch()
        assert self._order is not None
        self._dispatched_batches = self._consumed_batches
        for batch_index in range(self._consumed_batches, len(self)):
            start = batch_index * self.batch_size
            stop = min(start + self.batch_size, self.dataset_size)
            if self.drop_last and stop - start < self.batch_size:
                break
            batch = self._order[start:stop].tolist()
            self._dispatched_batches = batch_index + 1
            yield batch

    def mark_consumed(self, count: int = 1) -> None:
        count = int(count)
        if count <= 0:
            raise ValueError("count must be positive")
        if self._order is None:
            raise RuntimeError("no epoch has been dispatched")
        next_cursor = self._consumed_batches + count
        if next_cursor > self._dispatched_batches:
            raise RuntimeError("cannot consume a batch that has not been dispatched")
        self._consumed_batches = next_cursor

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "seed": self.seed,
            "epoch": self.epoch,
            "order": None if self._order is None else self._order.clone().cpu(),
            "consumed_batches": self._consumed_batches,
            "generator_state": self.generator.get_state().cpu(),
            # dispatched is diagnostic only; unconsumed prefetch is replayed.
            "dispatched_batches_at_capture": self._dispatched_batches,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        order = state.get("order")
        if order is not None:
            order = torch.as_tensor(order, dtype=torch.int64).cpu()
        consumed = int(state["consumed_batches"])
        self.epoch = int(state["epoch"])
        self._order = order
        self._consumed_batches = consumed
        self._dispatched_batches = consumed
        self.generator.set_state(torch.as_tensor(state["generator_state"], dtype=torch.uint8).cpu())
