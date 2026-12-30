# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Schedule one HiSparse follower at a time within a decode forward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.forward_context import get_forward_context, is_forward_context_available

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle


@dataclass(slots=True)
class _PendingGather:
    trigger: str
    target: HiSparseCacheHandle
    step: int
    rows: int

    def submit(self) -> None:
        runtime = self.target.runtime
        if runtime._swap_step != self.step or runtime._swap_staged:
            return
        # Core orders its copy stream after compute and records a layer event.
        # swap_in waits on that event immediately before attention.
        start = self.step * self.rows
        runtime._stage_this_layer(slice(start, start + self.rows))


def begin_layer(cache: HiSparseCacheHandle, trigger: str) -> None:
    """Run after Core has prepared every handle in the index group."""
    context = get_forward_context()
    pending = getattr(context, "_ascend_hisparse_pending", None)
    # A skipped trigger (e.g. a dense FFN) must not leak into a later MoE.
    # Core's swap_in stages any missing transfer at the consumer.
    context._ascend_hisparse_pending = None
    if cache.runtime.is_group_leader:
        if cache.prefetch_decode_group and not cache.draft_layer and len(cache.index_group_caches) > 1:
            # Core recomputes this flag on every prepare_group_for_batch.
            # Leave residency resolution and the leader's own gather in Core.
            cache.prefetch_decode_group = False
    elif trigger == "prolog" and pending is not None and pending.target is cache:
        pending.submit()


def plan_next_layer(cache: HiSparseCacheHandle, index: int, rows: int, trigger: str) -> None:
    """Use the same slice the leader resolved, without advancing a follower's step."""
    caches = cache.index_group_caches
    if index + 1 >= len(caches) or cache.draft_layer:
        return
    target = caches[index + 1]
    if not target.prefetch_decode_group or target.draft_layer or target.runtime._swap_staged:
        return
    step = cache.runtime._swap_step - 1
    get_forward_context()._ascend_hisparse_pending = _PendingGather(trigger, target, step, rows)


def submit_pending(trigger: str) -> None:
    """Consume a matching request at most once, including during graph capture."""
    if not is_forward_context_available():
        return
    context = get_forward_context()
    pending = getattr(context, "_ascend_hisparse_pending", None)
    if pending is not None and pending.trigger == trigger:
        context._ascend_hisparse_pending = None
        pending.submit()
