#!/usr/bin/env python3
"""Print the contents of a tela --dump-teacher safetensors file.

    python3 tools/read_teacher_dump.py dump.safetensors [--stats]

Needs only numpy (no safetensors package). `load(path)` returns (tensors, metadata) with
bf16 tensors widened to float32; video tensors are [C=24, T, H, W], audio [2, audio_t, 32].
Per-frame slice: tensors["x0_video.3"][:, t].
"""
import json
import struct
import sys

import numpy as np

DT = {"F32": np.float32, "F16": np.float16, "I32": np.int32, "I64": np.int64, "U8": np.uint8, "I8": np.int8}


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        meta = header.pop("__metadata__", {})
        out = {}
        for name, e in header.items():
            a, b = e["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if e["dtype"] == "BF16":
                arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                arr = np.frombuffer(raw, dtype=DT[e["dtype"]])
            out[name] = arr.reshape(e["shape"])
    return out, meta


def main():
    path = sys.argv[1]
    stats = "--stats" in sys.argv
    tensors, meta = load(path)
    print("metadata:")
    for k, v in meta.items():
        print(f"  {k} = {v}")
    print("tensors:")
    for k, v in tensors.items():
        line = f"  {k:<18} {str(tuple(v.shape)):<28} {v.dtype}"
        if stats and v.dtype.kind == "f":
            line += f"  mean={v.mean():+.4f} std={v.std():.4f}"
        print(line)
    if "sigmas" in tensors:
        print("per-step sigmas (video, audio, next_video, next_audio):")
        for i, row in zip(meta.get("steps_dumped", "").split(","), tensors["sigmas"]):
            print(f"  step {i}: {row.tolist()}")


if __name__ == "__main__":
    main()
