#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create assets/ from your own copy of Neutrino-2. Nothing in this repository contains model data.

    python3 prepare_model.py neutrino-2-server.weights assets

Writes four small files (456 KB) that the engine needs beside the checkpoint:
  manifest.txt        where each tensor sits in the checkpoint    (read from the checkpoint's own directory)
  mix16.bin           order of the 65,536 trellis states          (computed)
  rotations.bin       expert, embedding and output-layer rotations (asked from your fermion-research package)
  attn_rotations.bin  attention rotations                          (same)
The last two need `pip install fermion-research==0.3.28 torch` (Linux x86-64; WSL works). Copy assets/ to the board afterwards.
The results are derived from the model and fall under Fermion's license: keep them local, do not publish them.
"""
import argparse, hashlib, json, struct, sys, zlib
from pathlib import Path

WEIGHTS = "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"
EXPECT = {"manifest.txt": "8ccfa6b1dd39f9202c3ba33865485b5356072b0e63e083a34f7aed06aef335dd",
          "mix16.bin": "048ef8506fda282a5b913a129faceb881653f43e0cee7f81ae20e780da72b650",
          "rotations.bin": "dcd631ca7919bca79d3c56cbcc3a52feee03dea8eba713c726cd3df2c4423518",
          "attn_rotations.bin": "f592be0caa0bb8818bf4f1c4f339a9ffc993b78fbea3ccf552ed291afeaea3f9"}
DT = {"|u1": "u1", "|i1": "i1", "<f2": "f2", "<f4": "f4", "torch.bfloat16": "bf16", "torch.float32": "f4"}


def manifest(path):
    with open(path, "rb") as f:
        magic, size, digest = struct.unpack("<8sI32s", f.read(44))
        z = f.read(size)
    if magic != b"FERMV510" or hashlib.sha256(z).digest() != digest:
        sys.exit("not a readable neutrino-2-server.weights file")
    d = json.loads(zlib.decompress(z))
    out, pos = [], d["header_bytes"]
    for e, n, _ in d["entries"]:
        if e[2] == "array":
            kind, dt, shape = "array", DT[e[3]], e[4]
        elif e[2] == "side_v51":
            kind = e[3]["mode"]
            dt, shape = ("q8" if kind == "q8_g64" else DT[e[3]["dtype"]]), e[3]["shape"]
        elif e[2] == "vocab":
            kind, dt, shape = "vocab", "u1", [n]
        elif e[2] == "const" and n == 0:
            continue
        else:
            sys.exit(f"unknown entry {e[:3]}")
        s = list(shape) + [1] * (3 - len(shape))
        out.append(f"{e[0]}|{e[1]} {kind} {dt} {len(shape)} {s[0]} {s[1]} {s[2]} {pos} {n}")
        pos += n
    if pos != d["total_bytes"] or pos != Path(path).stat().st_size:
        sys.exit("checkpoint size does not match its directory (incomplete download?)")
    return (f"{len(out)} {pos}\n" + "\n".join(out) + "\n").encode()


def mix16():
    b = bytearray()
    for v in range(65536):
        v ^= v >> 8
        v = v * 0x88B5 & 0xFFFF
        v ^= v >> 7
        v = v * 0xDB2D & 0xFFFF
        v ^= v >> 9
        b += struct.pack("<H", v)
    return bytes(b)


def rotations():
    try:
        import torch
        from fermion._neutrino2._gpu import _codec as c
    except ImportError as e:
        sys.exit(f"{e}\nThe rotations need: pip install fermion-research==0.3.28 torch")
    cpu = torch.device("cpu")

    def pair(layer, name, k, cols):
        return (c.rot_ortho_q(layer, name, k, cpu).float().contiguous().numpy().astype("<f4").tobytes()
                + c.r3_signs(layer, name, cols, cpu).numpy().astype("i1").tobytes())
    experts = b"".join(pair(i, s, 9, w) for i in range(24) for s, w in (("dn", 1152), ("gu", 2304)))
    vocab = pair(0, "v51_embed", 9, 2304) + pair(0, "v51_head", 9, 2304)
    attention = b"".join(pair(i, "attn_in", 9, 2304) + pair(i, "o_in", 3, 3072) for i in range(24))
    return experts + vocab, attention


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights"); ap.add_argument("out", type=Path)
    ap.add_argument("--skip-hash", action="store_true", help="do not hash the 4.8 GB checkpoint")
    a = ap.parse_args()
    if not a.skip_hash:
        h = hashlib.sha256()
        with open(a.weights, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        if h.hexdigest() != WEIGHTS:
            sys.exit(f"checkpoint sha256 is {h.hexdigest()}\nexpected              {WEIGHTS}")
        print("checkpoint OK")
    files = {"manifest.txt": manifest(a.weights), "mix16.bin": mix16()}
    files["rotations.bin"], files["attn_rotations.bin"] = rotations()
    bad = [n for n, b in files.items() if hashlib.sha256(b).hexdigest() != EXPECT[n]]
    if bad:
        sys.exit(f"{', '.join(bad)} differ from the files the engine was tested with; nothing written")
    a.out.mkdir(parents=True, exist_ok=True)
    for n, b in files.items():
        (a.out / n).write_bytes(b)
        print(f"{n}: {len(b)} bytes, OK")


if __name__ == "__main__":
    main()
