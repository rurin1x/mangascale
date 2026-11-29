"""Exact upscaler used by the managed PyTorch runtime.

The worker is intentionally small: it loads a checkpoint through
resselt/resr, processes one RGB page with the reference exact tiler, and
returns interleaved float32 RGB. It is launched by MangaScale from a managed
portable runtime, so it must not depend on the user's Python installation.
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
READY = struct.Struct("<4sIII")
MAGIC = b"MSW1"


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
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available to the PyTorch runtime")
    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise SystemExit("this GPU does not support bfloat16")
    model = load_from_file(args.model)
    info = model.parameters_info
    if info.in_channels != 3:
        raise SystemExit(f"worker expects a 3-channel model, got {info.in_channels}")
    scale = int(info.upscale)
    if scale < 1 or scale > 8:
        raise SystemExit(f"unsupported model scale: {scale}")
    model = model.eval().to(device=device, dtype=dtype)
    tiler = ExactTileSize(args.tile)

    if args.probe:
        image = np.zeros((16, 16, 3), dtype=np.float32)
        output = process_tiles(
            image,
            model,
            target_scale=None,
            model_scale=scale,
            tiler=tiler,
            channels=3,
            dtype=dtype,
            device=device,
        )
        if torch.is_tensor(output):
            output = output.float().detach().cpu().numpy()
        if output.shape[:2] != (16 * scale, 16 * scale):
            raise SystemExit(f"probe returned {output.shape}")
        print(f"PROBE_OK {scale} {output.shape[0]} {output.shape[1]}", flush=True)
        return

    source = sys.stdin.buffer
    target = sys.stdout.buffer

    # The native side reads this before sending the first page. It carries the
    # model metadata that the native protocol cannot infer from a checkpoint.
    target.write(READY.pack(MAGIC, scale, 3, args.tile))
    target.flush()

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
            model_scale=scale,
            tiler=tiler,
            channels=3,
            dtype=dtype,
            device=device,
        )
        if torch.is_tensor(output):
            output = output.float().detach().cpu().numpy()
        output = np.ascontiguousarray(output, dtype=np.float32)
        out_height, out_width = output.shape[:2]
        target.write(OUT.pack(out_width, out_height))
        target.write(output.tobytes())
        target.flush()


if __name__ == "__main__":
    main()
