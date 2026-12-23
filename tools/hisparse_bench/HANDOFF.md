# HiSparse Optimization & Benchmark Handoff (Agent-Readable)

This document provides everything another agent needs to reproduce, benchmark, and continue optimizing HiSparse KV prefetch on Ascend NPU out of the box.

## 1. Repository & Branch State

- **Local repo**: `/home/l50066329/vllm-ascend-0.34.0`
- **Python venv**: `/home/l50066329/vllm-ascend-0.34.0/.venv/bin/python`
- **GitHub remote (`origin`)**: `https://github.com/rooikeee/vllm-ascend.git`
- **Branch**: `feat/hisparse-next-layer-prefetch` (always push to GitHub `origin`, never `gitcode`)
- **Git author (if global config is unset)**: `git -c user.name="qq_55864769" -c user.email="lichw19@hotmail.com" commit -s ...`

### Implemented Code Changes on This Branch

1. **Single-stage next-layer `submit` / `finish` prefetch** (`vllm_ascend/hisparse/split_prefetch.py`):
   - Replaced 75%/25% two-stage split prefetch with single-stage next-layer prefetch.
   - Leader layer stages only itself; follower layers are deferred and each layer submits 100% H2D gather for the next layer at a configurable trigger (`HISPARSE_NEXT_LAYER_PREFETCH=1`, `HISPARSE_PREFETCH_TRIGGER=megamoe|oproj|prolog`).
   - Synchronization (`finish`) is strictly deferred to `wait_for_staged_swap` before attention (`wait_after_oproj` removed).
2. **MegaMoE prefetch trigger** (`vllm_ascend/ops/fused_moe/moe_comm_method.py`):
   - Added `maybe_dispatch_hisparse_megamoe_prefetch(layer)` right before `self.mega_moe(...)`.
3. **Batched-rows gather kernel** (`vllm_ascend/ops/triton/hisparse.py`, `vllm_ascend/hisparse/cache_ops.py`):
   - Added `BATCHED_ROWS` mode (`HISPARSE_GATHER_BATCHED_ROWS=1`, default on) to `gather_rows_kernel`.
   - Collapses 2D `(PARALLEL_COLUMNS, rows)` grid into 1D `(PARALLEL_COLUMNS,)` to cap total AIV count and skip `count == 0` rows, avoiding AIV contention with `MegaMoe`.

### Prior Profiling Finding (Why `BATCHED_ROWS` Was Needed)

- Source profile: `/tmp/prof_plan_load_split/ep2_lbs8_miss100_023442` (EP2, `local_bs=8`, `HISPARSE_FORCE_MISS_COUNT=100`).
- With 2D grid `(16, 32) = 512` blocks, `oproj100` was slower than `native` (TPOT 14.94 ms vs 13.83 ms) because `gather_rows_kernel` (~50 us) overlapped with `MegaMoe` and slowed `MegaMoe` from **301.9 us to 492.5 us (+190.6 us / +63%)**.
- `HISPARSE_GATHER_BATCHED_ROWS=1` + small `HISPARSE_GATHER_PARALLEL_COLS` (`4` or `8`) is the primary hypothesis to eliminate this AIV contention.

## 2. Files Included in `tools/hisparse_bench/`

| Path | Purpose |
| --- | --- |
| `tools/hisparse_bench/run_hisparse_2card_opt.sh` | Main 2-card EP2/DP2 benchmark runner (runs `native`, `opt_megamoe_c8`, `opt_oproj_c8`, `opt_oproj_c4`) |
| `tools/hisparse_bench/experiment_bench.py` | OpenAI API benchmark driver (`--batches 16`, `--output-tokens 1024`, `--trim-tokens 64`) |
| `tools/hisparse_bench/experiment_replay.py` | `ReplayHiSparse` KV connector for 125K KV cache replay |
| `tools/hisparse_bench/bundle/gate_125k.py` | FastAPI middleware (`gate_125k.Gate`) for replay gating |
| `tools/hisparse_bench/bundle/load_125k.py` | 125K KV bundle loader |
| `tools/hisparse_bench/bundle/replay_125k.py` | 125K KV replay helper |
| `tools/hisparse_bench/bundle/kv_transfer.json` | Reference KV transfer config |
| `tools/hisparse_bench/bundle/sample_0_mdq.json` | Metadata for sample 0 (`mdq`) |
| `tools/hisparse_bench/bundle/sample_1_redb.json` | Metadata for sample 1 (`redb`) |
| `tools/hisparse_bench/bundle/SHA256SUMS` | SHA256 checksums for all bundle files including large `.c8` dumps |

## 3. Large Local Assets (Not in Git Due to GitHub 100 MiB Limit)

The 125K KV dump binaries are **6.1 GiB each (~13 GiB total)** and cannot be pushed directly to GitHub. They are stored locally on the test host:

- **Replay bundle directory**: `/home/l50066329/glm52_hisparse_prefetch_20261217/replay_ep8_20261220/bundle/`
  - `sample_0_mdq.c8` (6.1 GiB, sha256: `ca319b6ac5209d258578c9571c9a152c0a5c43f6ce2fb04c2eb6dcdacdbda1a8`)
  - `sample_1_redb.c8` (6.1 GiB, sha256: `aa73c0577270df966af56426bf608ae829b0c06f08c93e9e06eaea8904d4dd30`)
  - `sample_0_mdq/{indexer.bin,manifest.json,prompt.json}`
  - `sample_1_redb/{indexer.bin,manifest.json,prompt.json}`
- **10-layer GLM-5.2 model weights**: `/tmp/prof_plan_load_split/GLM-5.2-10layers`
- **CANN runtime**:
  - `/usr/local/Ascend/cann-9.2.1/set_env.sh`
  - `ASCEND_HOME_PATH=/home/l50066329/glm52_hisparse_prefetch_20261217/runtime/cann_overlay`
  - `ASCEND_OPP_PATH=/usr/local/Ascend/cann-9.2.1/opp`

## 4. Benchmark Configuration Summary

- **Topology**: 2 cards, EP2 / DP2 (`--data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel`)
- **Batch size**: `local_bs=8` (`--max-num-seqs 16`, `--batches 16` across DP2)
- **Model**: `GLM-5.2-10layers`, `--block-size 128`, `--max-model-len 126976`, `--kv-cache-dtype fp8`, `--quantization ascend`
- **Decode & MTP**: `--speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":false}'`
- **ACLGraph**: `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,8]}'`
- **MegaMoE**: `--additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":2}'`
- **HiSparse**: `--attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":8192}}'`, `HISPARSE_FORCE_MISS_COUNT=100`
- **4 test modes in `run_hisparse_2card_opt.sh`**:
  1. `native`: `HISPARSE_NEXT_LAYER_PREFETCH=0 HISPARSE_GATHER_BATCHED_ROWS=0 HISPARSE_GATHER_PARALLEL_COLS=128`
  2. `opt_megamoe_c8`: `HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=megamoe HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=8`
  3. `opt_oproj_c8`: `HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=oproj HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=8`
  4. `opt_oproj_c4`: `HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=oproj HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=4`

## 5. How to Run (Important `npu-run` Note)

Do **not** run `npu-run wait` inside a non-interactive tool command that exits (killed background processes leave leases idle and reclaimed after `idle_reclaim_sec: 120`). Run in an interactive terminal or persistent `tmux`/`screen`:

```bash
npu-run request -n 2 --reason "hisparse 2card opt bench" \
  && npu-run wait \
  && npu-run run -- bash /home/l50066329/vllm-ascend-0.34.0/tools/hisparse_bench/run_hisparse_2card_opt.sh \
  && npu-run release
```

## 6. CPU Unit Tests (No NPU Required)

```bash
cd /home/l50066329/vllm-ascend-0.34.0
TORCH_DEVICE_BACKEND_AUTOLOAD=0 .venv/bin/pytest -sv \
  tests/ut/hisparse/test_hisparse_worker.py \
  tests/ut/hisparse/test_hisparse_foundation_cpu.py
```

