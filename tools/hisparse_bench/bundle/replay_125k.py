"""vLLM 0.35 MultiConnector child. Import real GLM52 Host Source and Indexer pages."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    SupportsHMA,
)
from vllm_ascend.hisparse.binding import hisparse_indexer_transfer_views

from load_125k import NAMES, load, manifest


@dataclass
class ReplayMeta(KVConnectorMetadata):
    transfers: dict


class ReplayHiSparse(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.cfg = kv_cache_config
        self.conf = vllm_config
        self.todo = {}
        self.ready = set()
        self.views = {}
        self.samples = {}
        self.active = set()
        self.rank = int(vllm_config.parallel_config.data_parallel_rank)
        self.checked = set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if request.request_id in self.active:
            return 0, False
        if request.num_tokens != 125000 or num_computed_tokens:
            raise ValueError(
                ("Unexpected prefix", request.num_tokens, num_computed_tokens)
            )
        return 124999, True

    def may_load_async(self, request):
        return True

    def get_loaded_kv_cache_group_ids(self, request):
        return self.cfg.transfer_group_ids

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if not num_external_tokens:
            return
        name = request.kv_transfer_params["sample_name"]
        if num_external_tokens != 124999 or name not in NAMES:
            raise ValueError("Unknown 125K replay request")
        ids = blocks.get_block_ids()
        table = {g: list(ids[g][:977]) for g in self.cfg.transfer_group_ids}
        for g, row in table.items():
            assert len(set(row)) == len(row) == 977 and min(row) > 0, (
                g,
                len(row),
                min(row),
                max(row),
            )
        self.active.add(request.request_id)
        self.todo[request.request_id] = (name, table)

    def request_finished_all_groups(self, request, block_ids):
        self.active.discard(request.request_id)
        return False, None

    def build_connector_meta(self, scheduler_output):
        todo, self.todo = self.todo, {}
        return ReplayMeta(todo)

    def register_kv_caches(self, kv_caches):
        self.views = {}
        self.samples = {}
        context = self.conf.compilation_config.static_forward_context
        print(
            "HS_REG groups",
            [
                (i, g.role, len(g.layer_names), g.layer_names[:2])
                for i, g in enumerate(self.cfg.kv_cache_groups)
            ],
            flush=True,
        )
        for i in self.cfg.transfer_group_ids:
            g = self.cfg.kv_cache_groups[i]
            for name in g.layer_names:
                layer = int(re.search(r"layers\.(\d+)\.", name)[1])
                tensors = kv_caches[name]
                tensors = (
                    (tensors,) if isinstance(tensors, torch.Tensor) else tuple(tensors)
                )
                if name == g.layer_names[0]:
                    print(
                        "HS_VIEW",
                        i,
                        name,
                        [
                            (tuple(t.shape), t.stride(), t.dtype, t.device)
                            for t in tensors
                        ],
                        flush=True,
                    )
                if i in self.cfg.host_group_ids:
                    (t,) = tensors
                    assert (
                        t.device.type == "cpu"
                        and t.dtype == torch.float8_e4m3fn
                        and t[0].numel() == 128 * 656
                    ), (name, t.shape, t.dtype)
                    self.views[i, name] = (
                        layer,
                        t.view(torch.uint8).view(-1, 128, 656).numpy(),
                    )
                else:
                    assert "indexer" in name, name
                    self.views[i, name] = (
                        layer,
                        hisparse_indexer_transfer_views(tensors, context[name]),
                    )
        for s in NAMES:
            host, tensors, _ = load(s)
            types = {
                (e["layer_name"], e["tensor_idx"]): e["dtype"]
                for e in manifest(s)["indexer"]["entries"]
            }
            inds = {}
            for (i, name), (layer, targets) in self.views.items():
                if i in self.cfg.host_group_ids:
                    continue
                for j, t in enumerate(targets):
                    pages = tensors.pop((name, j))
                    if (
                        types[name, j] != str(t.dtype)
                        or pages.shape[1] != t[0].numel() * t.element_size()
                    ):
                        raise ValueError(
                            f"Unexpected Indexer layout: {name}, tensor {j}, {t.shape}, {t.dtype}"
                        )
                    inds[i, name, j] = torch.from_numpy(pages).view(
                        977, *t.view(torch.uint8).shape[1:]
                    )
            if tensors or len(inds) != 38:
                raise ValueError(f"Incomplete Indexer mapping for {s}")
            self.samples[s] = host, inds
        assert len([1 for i, n in self.views if i in self.cfg.host_group_ids]) == 79
        print("FP8_READY", self.rank, "79 main 38 index", flush=True)

    def start_load_kv(self, forward_context, **kwargs):
        tr = self._get_connector_metadata().transfers
        if not tr:
            return
        start = time.monotonic()

        def import_source(task):
            target, idx, src = task
            if idx[-1] - idx[0] == 976 and np.all(np.diff(idx) == 1):
                np.copyto(target[idx[0] : idx[-1] + 1], src)
            else:
                target[idx] = src
            for p in [0, 490, 976]:
                if not np.array_equal(target[idx[p]], src[p]):
                    raise ValueError("Host import mismatch")

        for rid, (sample, table) in tr.items():
            host, inds = self.samples[sample]
            tasks = []
            runs = {}
            for g, ids in table.items():
                ids = np.array(ids, dtype=np.int64)
                order = np.argsort(ids)
                sorted_ids = ids[order]
                parts = np.split(order, np.flatnonzero(np.diff(sorted_ids) != 1) + 1)
                runs[g] = [
                    (int(ids[part[0]]), len(part), torch.from_numpy(part))
                    for part in parts
                ]
            for (i, name), (layer, target) in self.views.items():
                if i not in self.cfg.host_group_ids:
                    continue
                assert max(table[i]) < target.shape[0]
                tasks.append((target, np.array(table[i]), host[layer]))
            assert len(tasks) == 79
            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(import_source, tasks))
            for (i, name, j), buf in inds.items():
                t = self.views[i, name][1][j].view(torch.uint8)
                assert max(table[i]) < len(t)
                for first, n, order in runs[i]:
                    src = buf.index_select(0, order)
                    t[first : first + n].copy_(src, non_blocking=True)
            torch.npu.synchronize()
            if sample not in self.checked:
                for (i, name, j), buf in inds.items():
                    t = self.views[i, name][1][j].view(torch.uint8)
                    for p in [0, 976]:
                        assert torch.equal(t[table[i][p]].cpu(), buf[p]), (name, j, p)
                self.checked.add(sample)
                print("FP8_VERIFIED", self.rank, sample, "main=79 index=38", flush=True)
            self.ready.add(rid)
        print(
            "FP8_IMPORT",
            self.rank,
            len(tr),
            "tokens",
            len(tr) * 124999,
            "seconds",
            round(time.monotonic() - start, 3),
            flush=True,
        )

    def get_finished(self, finished_req_ids):
        ready, self.ready = self.ready, set()
        return None, ready or None

    def wait_for_layer_load(self, *a, **k):
        pass

    def save_kv_layer(self, *a, **k):
        pass

    def wait_for_save(self):
        pass

    def shutdown(self):
        self.unregister_kv_caches()

    def unregister_kv_caches(self):
        self.views.clear()
        self.samples.clear()
