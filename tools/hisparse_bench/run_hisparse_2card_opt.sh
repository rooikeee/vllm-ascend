#!/usr/bin/env bash
set -euo pipefail

run=/home/l50066329/glm52_hisparse_prefetch_20261217/replay_ep8_20261220
exp=$(dirname "$run")
repo=/home/l50066329/vllm-ascend-0.34.0
python="$repo/.venv/bin/python"
model=/tmp/prof_plan_load_split/GLM-5.2-10layers
out=/tmp/prof_plan_load_split/ep2_lbs8_submit_finish_$(date +%H%M%S)
cards=2
max_seqs=16
host_pool=$((4 * max_seqs + 4))
mkdir -p "$out"
echo "OUT_DIR=$out"

source /usr/local/Ascend/cann-9.2.1/set_env.sh
export PYTHONPATH="$run:$run/bundle:$repo:$run/trace${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export VLLM_USE_V2_MODEL_RUNNER=1 OMP_NUM_THREADS=24
export ASCEND_HOME_PATH="$exp/runtime/cann_overlay"
export ASCEND_OPP_PATH=/usr/local/Ascend/cann-9.2.1/opp
export HCCL_BUFFSIZE=400 HCCL_UB_MULTI_CHANNEL_NUM=1 HCCL_OP_EXPANSION_MODE=CCU_MS
export TASK_QUEUE_ENABLE=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HISPARSE_FORCE_MISS_COUNT=100

server_pid=
stop_server() {
    if [[ -z "$server_pid" ]]; then return; fi
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
        if ! kill -0 -- "-$server_pid" 2>/dev/null; then break; fi
        sleep 0.5
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

run_one() {
    local mode=$1
    local port=$2
    shift 2
    local sub="$out/$mode"
    mkdir -p "$sub"
    export KV_MATRIX_TAG=$("$python" -c 'import secrets; print(secrets.token_hex(16))')
    export ASCEND_PROCESS_LOG_PATH="$sub"

    local replay='{"kv_connector":"ReplayHiSparse","kv_connector_module_path":"experiment_replay","kv_role":"kv_consumer"}'
    local attention='{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":8192}}'
    local transfer="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$host_pool}},$replay]}}"
    local additional='{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":2}'
    local capture='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,8]}'

    echo "=== [$mode] starting EP2 MegaMoE server (local_bs=8, miss=100) on port $port ($*) ==="
    cd "$repo"
    setsid env "$@" "$python" -m vllm.entrypoints.openai.api_server \
        --model "$model" --served-model-name decode-bench \
        --host 127.0.0.1 --port "$port" --middleware gate_125k.Gate \
        --distributed-executor-backend mp \
        --data-parallel-size "$cards" --data-parallel-size-local "$cards" \
        --data-parallel-address 127.0.0.1 --data-parallel-rpc-port "$((port + 1000))" \
        --tensor-parallel-size 1 --enable-expert-parallel \
        --block-size 128 --max-model-len 126976 --max-num-batched-tokens 64 \
        --max-num-seqs "$max_seqs" --gpu-memory-utilization 0.92 \
        --trust-remote-code --quantization ascend --seed 42 --generation-config vllm \
        --no-enable-prefix-caching --enable-prompt-tokens-details \
        --enable-per-request-metrics --kv-cache-dtype fp8 \
        --kernel-config '{"enable_jit_warmup":false}' \
        --compilation-config "$capture" \
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":false}' \
        --attention-config "$attention" --additional-config "$additional" \
        --kv-transfer-config "$transfer" \
        > "$sub/server.log" 2>&1 &
    server_pid=$!

    local ok=0
    for _ in $(seq 1 420); do
        if ! kill -0 "$server_pid" 2>/dev/null; then break; fi
        if grep -q 'EngineCore failed to start' "$sub/server.log"; then break; fi
        if curl --silent --fail --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
            ok=1
            break
        fi
        sleep 2
    done
    if [[ "$ok" != "1" ]]; then
        echo "[$mode] startup failed"
        tail -40 "$sub/server.log"
        stop_server
        return 1
    fi

    echo "=== [$mode] running batch=16 (local_bs=8) bench ==="
    "$python" -B -u "$run/experiment_bench.py" \
        --variant hisparse --dp-size "$cards" --url "http://127.0.0.1:$port" \
        --batches 16 --output-tokens 1024 --warmup 0 --repeat 1 --trim-tokens 64 \
        --stagger-ms 5 --timeout 240 --output "$sub/bs16.json"
    stop_server
    sleep 3
}

run_one native 18170 HISPARSE_NEXT_LAYER_PREFETCH=0 HISPARSE_GATHER_BATCHED_ROWS=0 HISPARSE_GATHER_PARALLEL_COLS=128
run_one opt_megamoe_c8 18172 HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=megamoe HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=8
run_one opt_oproj_c8 18174 HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=oproj HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=8
run_one opt_oproj_c4 18176 HISPARSE_NEXT_LAYER_PREFETCH=1 HISPARSE_PREFETCH_TRIGGER=oproj HISPARSE_GATHER_BATCHED_ROWS=1 HISPARSE_GATHER_PARALLEL_COLS=4
echo "EP2_SUBMIT_FINISH_DONE $out"
