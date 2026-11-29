"""Optional exact GFISR upscaler used by the native editor.

This worker is intentionally small: it loads the original checkpoint through
resselt/resr, processes one RGB page with the reference exact tiler, and returns
interleaved float32 RGB. It is only launched when the owner supplies a Python
environment with torch and the reference packages.
"""

from __future__ import annotations

import argparse
import struct
import sys
import typing

import typing_extensions

if not hasattr(typing, "Self"):
    typing.Self = typing_extensions.Self

import numpy as np
import torch
from resr.tiling import ExactTileSize, process_tiles
from resselt import load_from_file

HEADER = struct.Struct("<III")
OUT = struct.Struct("<II")


def read_exact(stream, size: int) -> bytes:
    data = bytearray(size)
    view = memoryview(data)
    offset = 0
    while offset < size:
        count = stream.readinto(view[offset:])
        if not count:
            raise EOFError("worker input closed")
        offset += count
    return bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tile", type=int, default=896)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to the PyTorch reference worker")
    model = load_from_file(args.model)
    model = model.eval().to(device="cuda", dtype=torch.float32)
    tiler = ExactTileSize(args.tile)
    source = sys.stdin.buffer
    target = sys.stdout.buffer
    while True:
        try:
            header = read_exact(source, HEADER.size)
        except EOFError:
            break
        width, height, channels = HEADER.unpack(header)
        if channels != 3 or width == 0 or height == 0:
            raise SystemExit("worker expects non-empty RGB input")
        rgb = np.frombuffer(read_exact(source, width * height * 3), dtype=np.uint8)
        image = rgb.reshape(height, width, 3).astype(np.float32) / np.float32(255.0)
        output = process_tiles(
            image,
            model,
            target_scale=None,
            model_scale=4,
            tiler=tiler,
            channels=3,
            dtype=torch.float32,
            device=torch.device("cuda"),
        )
        output = np.ascontiguousarray(output, dtype=np.float32)
        out_height, out_width = output.shape[:2]
        target.write(OUT.pack(out_width, out_height))
        target.write(output.tobytes())
        target.flush()


if __name__ == "__main__":
    main()
