#!/usr/bin/env python3
"""CPU loader for the two GLM-5.2 125K FP8 replay samples."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ("sample_0_mdq", "sample_1_redb")
SHAPE = (79, 977, 128, 656)
WIDTH = {"torch.bfloat16": 2, "torch.float8_e4m3fn": 1, "torch.float32": 4}


def manifest(name, root=ROOT):
    if name not in NAMES:
        raise ValueError(f"Unknown sample {name}")
    meta = json.loads((Path(root) / name / "manifest.json").read_bytes())
    expected = dict(
        format="glm52_main_c8_indexer_v1",
        dump_name=name,
        prompt_len=125000,
        history_tokens=124999,
        block_size=128,
        logical_blocks=977,
        valid_in_last_block=71,
        padding_rows=57,
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong 125K manifest for {name}")
    return meta


def prompt_ids(name, root=ROOT):
    info = manifest(name, root)
    raw = (Path(root) / name / "prompt.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["prompt"]["sha256"]:
        raise ValueError(f"Prompt checksum mismatch for {name}")
    prompt = json.loads(raw)
    ids = prompt["prompt_token_ids"]
    if prompt["name"] != name or len(ids) != info["prompt_len"]:
        raise ValueError(f"Wrong prompt for {name}")
    return ids


def load(name, root=ROOT):
    """Return main bytes, Indexer pages keyed by (layer_name, tensor_idx), and prompt IDs."""
    info = manifest(name, root)
    main, index = info["main"], info["indexer"]
    main_path = Path(root) / (name + ".c8")
    index_path = Path(root) / name / "indexer.bin"
    if (
        tuple(main["shape"]) != SHAPE
        or main_path.stat().st_size != main["nbytes"]
        or main["nbytes"] != np.prod(SHAPE)
    ):
        raise ValueError(f"Wrong main cache shape or size for {name}")
    if index_path.stat().st_size != index["nbytes"]:
        raise ValueError(f"Wrong Indexer cache size for {name}")
    raw = np.memmap(main_path, mode="r", dtype="u1", shape=SHAPE)
    # Copy-on-write makes torch.from_numpy safe without changing the shared cache.
    buf = np.memmap(index_path, mode="c", dtype="u1")
    tensors = {}
    offset = 0
    for e in index["entries"]:
        key = (e["layer_name"], e["tensor_idx"])
        n = 977 * int(np.prod(e["block_shape"])) * WIDTH[e["dtype"]]
        if (
            key in tensors
            or e["offset_bytes"] != offset
            or e["nbytes"] != n
            or e["block_shape"][:2] != [128, 1]
        ):
            raise ValueError(f"Bad Indexer layout for {key}")
        tensors[key] = buf[offset : offset + n].reshape(977, -1)
        offset += n
    if offset != buf.size or len(tensors) != 38:
        raise ValueError(f"Incomplete Indexer cache for {name}")
    return raw, tensors, prompt_ids(name, root)


if __name__ == "__main__":
    for name in NAMES:
        raw, tensors, tokens = load(name)
        if raw[:, -1, 71:].any():
            raise ValueError(f"Invalid main padding for {name}")
        for entry in manifest(name)["indexer"]["entries"]:
            pages = tensors[entry["layer_name"], entry["tensor_idx"]]
            if hashlib.sha256(pages[0]).hexdigest() != entry["block0_sha256"]:
                raise ValueError(f"Indexer first page mismatch for {name}")
            if pages[-1].reshape(128, -1)[71:].any():
                raise ValueError(f"Invalid Indexer padding for {name}")
        print(
            name,
            raw.shape,
            len(tensors),
            "Indexer tensors,",
            len(tokens),
            "input tokens, padding OK",
        )
