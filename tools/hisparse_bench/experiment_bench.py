#!/usr/bin/env python3
"""125K replay. Based on real_kv_tools/benchmark_real_decode_stagger.py, same timing formula."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import threading
import time
from pathlib import Path

import requests

from load_125k import NAMES, ROOT, prompt_ids


def decode_counters(url):
    names = (
        "num_preemptions",
        "external_prefix_cache_hits",
        "spec_decode_num_draft_tokens",
        "spec_decode_num_accepted_tokens",
    )
    response = requests.get(url.rstrip("/") + "/metrics", timeout=10)
    response.raise_for_status()
    counters = {}
    for name in names:
        samples = re.findall(
            rf"^vllm:{name}_total(?:\{{[^\n]*?\}})? ([\d.eE+-]+)$",
            response.text,
            re.MULTILINE,
        )
        if samples:
            counters[name] = sum(map(float, samples))
    return counters


def completion(
    url, prompt_ids, sample_name, output_tokens, due, timeout, stagger_s=0.0, rank=None
):
    payload = {
        "model": "decode-bench",
        "prompt": prompt_ids,
        "max_tokens": output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "detokenize": False,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "kv_transfer_params": {"sample_name": sample_name},
    }
    headers = {"Accept-Encoding": "identity"}
    if rank is not None:
        headers["X-data-parallel-rank"] = str(rank)
    due.wait()
    if stagger_s > 0:
        time.sleep(stagger_s)
    started = time.monotonic()
    usage = None
    finish = None
    chunks = []
    ids = []
    with requests.post(
        url, json=payload, stream=True, timeout=(10, timeout), headers=headers
    ) as response:
        response.raise_for_status()
        for data in response.iter_lines(chunk_size=None):
            if data == b"data: [DONE]":
                break
            if not data.startswith(b"data: "):
                continue
            stamp = time.monotonic()
            event = json.loads(data[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("token_ids") or []
                if delta:
                    ids.extend(delta)
                    chunks.append((stamp, len(delta)))
        else:
            raise RuntimeError("Incomplete completion stream")
    if (
        not usage
        or usage["completion_tokens"] != output_tokens
        or usage["prompt_tokens"] != len(prompt_ids)
    ):
        raise RuntimeError(f"Unexpected usage {usage}")
    if len(ids) != output_tokens or finish != "length":
        raise RuntimeError(
            f"Unexpected stream tokens or finish reason {len(ids)} {finish}"
        )
    return {
        "sample_name": sample_name,
        "requested_rank": rank,
        "started_s": started,
        "first_token_s": chunks[0][0],
        "last_token_s": chunks[-1][0],
        "ttft_s": chunks[0][0] - started,
        "request_wall_seconds": chunks[-1][0] - started,
        "chunks": chunks,
        "sample_head_ids": ids[:64],
        "output_token_ids": ids,
        "tokens_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    }


def assignment(index, samples, pin_dp, dp_size):
    if pin_dp:
        rank = index % dp_size
        # With two samples alternate within a rank as well as across ranks.
        return samples[(rank + index // dp_size) % len(samples)], rank
    return samples[index % len(samples)], None


def save_wave(directory, wave):
    stem = f"b{wave['batch']}_{wave['wave']}"
    path = directory / (stem + ".json")
    temp = directory / (stem + ".tmp")
    temp.write_text(json.dumps(wave), encoding="utf-8")
    temp.replace(path)
    print(f"SAVED wave {path.name}", flush=True)


def admission(args, action):
    r = requests.post(
        args.url.rstrip("/") + "/_local_replay_batch",
        params={"action": action},
        headers={"X-Replay-Tag": os.environ["KV_MATRIX_TAG"]},
        timeout=40,
    )
    r.raise_for_status()
    return r.json()["n"]


def measure_wave(args, samples, batch, wave):
    due = threading.Barrier(batch)
    before = decode_counters(args.url)
    admission(args, "begin")
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as pool:
        calls = [
            pool.submit(
                completion,
                args.url.rstrip("/") + "/v1/completions",
                sample["prompt_token_ids"],
                sample["name"],
                args.output_tokens,
                due,
                args.timeout,
                i * args.stagger_ms / 1000.0,
                rank,
            )
            for i in range(batch)
            for sample, rank in [assignment(i, samples, args.pin_dp, args.dp_size)]
        ]
        try:
            for _ in range(450):
                n = admission(args, "count")
                if n == batch:
                    break
                if any(c.done() for c in calls):
                    for c in calls:
                        if c.done():
                            c.result()
                    raise RuntimeError("Premature response from engine")
                time.sleep(0.1)
            else:
                raise RuntimeError(f"Admission incomplete {n}/{batch}")
            time.sleep(0.3)
            print(f"Admitted {n} requests before Decode", flush=True)
        finally:
            admission(args, "resume")
        outputs = [call.result() for call in calls]
    after = decode_counters(args.url)
    counter_deltas = {
        name: after[name] - before[name] for name in before.keys() & after.keys()
    }
    if "external_prefix_cache_hits" in counter_deltas:
        expected_hits = batch * (args.prompt_tokens - 1)
        for _ in range(20):
            if counter_deltas["external_prefix_cache_hits"] >= expected_hits:
                break
            time.sleep(0.25)
            after = decode_counters(args.url)
            counter_deltas = {
                name: after[name] - before[name] for name in before.keys() & after.keys()
            }
        if counter_deltas["external_prefix_cache_hits"] != expected_hits:
            raise RuntimeError(f"Expected {expected_hits} cached tokens, saw {counter_deltas}")
    if counter_deltas.get("num_preemptions", 0) != 0:
        raise RuntimeError(f"Server recorded preemption during batch {batch}")
    starts = []
    for output in outputs:
        count = 0
        for stamp, tokens in output["chunks"]:
            count += tokens
            if count >= args.trim_tokens:
                starts.append(stamp)
                break
    begin = max(starts)
    end = min(output["last_token_s"] for output in outputs)
    if end <= begin:
        print(f"No common decode window for {batch} requests. Recording end-to-end times.", flush=True)
    decode_tokens = sum(
        tokens
        for output in outputs
        for stamp, tokens in output["chunks"]
        if begin < stamp <= end
    )
    window_s = max(0.0, end - begin)
    tps = decode_tokens / window_s if window_s and decode_tokens else None
    tpot_ms = 1000.0 * batch / tps if tps else None
    draft = counter_deltas.get("spec_decode_num_draft_tokens", 0.0)
    acc = counter_deltas.get("spec_decode_num_accepted_tokens", 0.0)
    acc_rate = (acc / draft) if draft > 0 else None
    return {
        "batch": batch,
        "wave": wave,
        "window_seconds": window_s,
        "wave_wall_seconds": max(r["last_token_s"] for r in outputs) - min(r["started_s"] for r in outputs),
        "mean_request_wall_seconds": statistics.mean(r["request_wall_seconds"] for r in outputs),
        "mean_ttft_s": statistics.mean(r["ttft_s"] for r in outputs),
        "e2e_tps": sum(len(r["output_token_ids"]) for r in outputs)
        / (max(r["last_token_s"] for r in outputs) - min(r["started_s"] for r in outputs)),
        "decode_tokens": decode_tokens,
        "decode_tps": tps,
        "tpot_ms": tpot_ms,
        "mtp_accept_rate": acc_rate,
        "counter_deltas": counter_deltas,
        "requests": outputs,
    }


def format_metric(value):
    return "N/A" if value is None else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18050")
    parser.add_argument("--dump-dir", default=str(ROOT))
    parser.add_argument("--prompt-tokens", type=int, choices=(125000,), default=125000)
    parser.add_argument("--sample-name", default="")
    parser.add_argument("--batches", type=int, nargs="+", required=True)
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--trim-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--stagger-ms", type=float, default=30.0)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--pin-dp", action="store_true", help="Use X-data-parallel-rank"
    )
    parser.add_argument("--variant", required=True, choices=("hisparse", "echo"))
    parser.add_argument("--dp-size", required=True, type=int, choices=(4, 8))
    args = parser.parse_args()
    expected_batches = {args.dp_size * n for n in (1, 2, 4, 8, 16)}
    if len(set(args.batches)) != len(args.batches) or not set(args.batches) <= expected_batches:
        parser.error(f"Pass distinct global batches from {sorted(expected_batches)}")
    if (
        args.repeat < 1
        or args.warmup < 0
        or not 0 < args.trim_tokens < args.output_tokens
    ):
        parser.error("Invalid wave counts or trim length")
    if not 0 < args.prompt_tokens <= 126976 - args.output_tokens:
        parser.error("Invalid prompt length or model length exceeded")
    out_path = Path(args.output)
    if out_path.exists():
        parser.error("Use a new output name")
    wave_dir = out_path.with_name(out_path.name + ".waves")

    dump_root = Path(args.dump_dir)
    samples = [
        dict(name=name, prompt_token_ids=prompt_ids(name, dump_root)) for name in NAMES
    ]
    if args.sample_name:
        samples = [s for s in samples if s["name"] == args.sample_name]
    assert samples, (
        f"No samples matching {args.sample_name!r} with prompt.json in {dump_root}"
    )
    print(
        f"Loaded {len(samples)} real samples: {[s['name'] for s in samples]}",
        flush=True,
    )

    if any(len(s["prompt_token_ids"]) != args.prompt_tokens for s in samples):
        raise ValueError("Unexpected prompt length")
    if [s["name"] for s in samples] != [
        "sample_0_mdq",
        "sample_1_redb",
    ] and not args.sample_name:
        raise ValueError("Unexpected sample set")
    wave_dir.mkdir(parents=True, exist_ok=False)
    results = {
        "variant": args.variant,
        "pin_dp": args.pin_dp,
        "dp_size": args.dp_size,
        "stagger_ms": args.stagger_ms,
        "url": args.url,
        "dump_dir": args.dump_dir,
        "samples": [s["name"] for s in samples],
        "prompt_tokens": len(samples[0]["prompt_token_ids"]),
        "output_tokens": args.output_tokens,
        "trim_tokens": args.trim_tokens,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "batches": [],
    }

    (wave_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    for batch in args.batches:
        print(f"=== Running batch={batch} ===", flush=True)
        for w in range(args.warmup):
            warm = measure_wave(args, samples, batch, f"warmup_{w}")
            save_wave(wave_dir, warm)
            print(
                f"  warmup {w}: tps={format_metric(warm['decode_tps'])} tpot={format_metric(warm['tpot_ms'])}ms "
                f"acc={warm['mtp_accept_rate']} ttft={max(r['ttft_s'] for r in warm['requests']):.2f}s",
                flush=True,
            )
        waves = []
        for r in range(args.repeat):
            res = measure_wave(args, samples, batch, r)
            save_wave(wave_dir, res)
            waves.append(res)
            print(
                f"  repeat {r}: tps={format_metric(res['decode_tps'])} tpot={format_metric(res['tpot_ms'])}ms "
                f"acc={res['mtp_accept_rate']} win={res['window_seconds']:.2f}s toks={res['decode_tokens']}",
                flush=True,
            )
        tps_list = [w["decode_tps"] for w in waves if w["decode_tps"] is not None]
        tpot_list = [w["tpot_ms"] for w in waves if w["tpot_ms"] is not None]
        acc_list = [
            w["mtp_accept_rate"] for w in waves if w["mtp_accept_rate"] is not None
        ]
        # Strip bulky per-chunk arrays from output JSON to keep summary crisp, retain sha & head_ids
        compact_waves = []
        for w in waves:
            cw = dict(w)
            cw["requests"] = [
                {k: v for k, v in rq.items() if k != "chunks"} for rq in w["requests"]
            ]
            compact_waves.append(cw)
        summary = {
            "batch": batch,
            "local_bs": batch // args.dp_size,
            "wave_wall_seconds_mean": statistics.mean(w["wave_wall_seconds"] for w in waves),
            "request_wall_seconds_mean": statistics.mean(w["mean_request_wall_seconds"] for w in waves),
            "ttft_s_mean": statistics.mean(w["mean_ttft_s"] for w in waves),
            "e2e_tps_per_card": statistics.mean(w["e2e_tps"] for w in waves) / args.dp_size,
            "tps_per_card_mean": statistics.mean(tps_list) / args.dp_size if tps_list else None,
            "tps_values": tps_list,
            "tps_mean": statistics.mean(tps_list) if tps_list else None,
            "tpot_ms_mean": statistics.mean(tpot_list) if tpot_list else None,
            "mtp_accept_rate_mean": statistics.mean(acc_list) if acc_list else None,
            "waves": compact_waves,
        }
        results["batches"].append(summary)
        print(
            f"SUMMARY batch={batch}: tps_mean={format_metric(summary['tps_mean'])} tok/s "
            f"tpot_mean={format_metric(summary['tpot_ms_mean'])} ms acc_mean={summary['mtp_accept_rate_mean']}",
            flush=True,
        )

        tmp = wave_dir / "summary.tmp"
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp.replace(out_path)
        print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
