# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Schedule one HiSparse follower at a time within a decode forward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

if TYPE_CHECKING:
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle


@dataclass(slots=True)
class _PendingGather:
    trigger: str
    target: HiSparseCacheHandle
    step: int
    rows: int
    prefix_submitted: bool = False

    def submit(self) -> None:
        runtime = self.target.runtime
        if runtime._swap_step != self.step or runtime._swap_staged:
            return
        start = self.step * self.rows
        rows = slice(start, start + self.rows)
        if self.trigger == "oproj_prolog":
            shared = runtime.index_group.shared_topk
            source = shared.swap_host_physical_rows[rows]
            if runtime.cache_ops.supports_split_gather(runtime.hot.cache, source):
                stream = runtime.index_group.copy_stream
                # Order each part after its own trigger, with the tail also
                # ordered after the prefix by the shared copy stream.
                stream.wait_stream(torch.accelerator.current_stream())
                with stream:
                    runtime.cache_ops.hisparse_gather_compact(
                        runtime.host_cache,
                        runtime.hot.cache,
                        source,
                        shared.swap_device_physical_rows[rows],
                        shared.swap_counts[rows],
                        tail=self.prefix_submitted,
                    )
                    if not self.prefix_submitted:
                        self.prefix_submitted = True
                        return
                    # Core's swap_in must never consume a partial layer.
                    if runtime._layer_ready_event is None:
                        runtime._layer_ready_event = torch.Event()
                    runtime._layer_ready_event.record(stream)
                    runtime._swap_staged = True
                return
        runtime._stage_this_layer(rows)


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
    elif pending is not None and pending.target is cache and pending.trigger == trigger:
        if trigger == "prolog" or pending.prefix_submitted:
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
    if pending is None or pending.prefix_submitted:
        return
    if pending.trigger == trigger or (pending.trigger == "oproj_prolog" and trigger == "oproj"):
        pending.submit()
        if not pending.prefix_submitted:
            context._ascend_hisparse_pending = None
