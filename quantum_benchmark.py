"""Per-batch benchmark for the quantum-computation models (torch path).

FP32 / complex64 baseline, single GPU or CPU, inputs resident on device.
GPU memory fields are null without CUDA; no numbers are fabricated.

Usage:
  python quantum_benchmark.py --device auto --variant efficient \
      --batches 1 8 32 128 512 --out quantum_benchmark.json

Licensed under the Apache License, Version 2.0.  See ``LICENSE``.
"""
import argparse
import json
import time

import torch

from quantum_device import (generative_logits_torch, physical_predict_torch,
                            resolve_device)

VARIANTS = ["discrete", "trained", "efficient", "dual"]


def make_input(variant, batch, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    if variant == "dual":
        return torch.randint(0, 81, (batch, 8), generator=g).to(device)
    return torch.randn(batch, 16, generator=g).to(device)


def run(variant, x, device):
    if variant == "dual":
        return generative_logits_torch(x, "quantum_dual_weights.npz", device)
    return physical_predict_torch(x, variant=variant, device=device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--variant", choices=VARIANTS, default="efficient")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 128, 512])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--out")
    args = p.parse_args()
    device = resolve_device(args.device)
    results = []
    with torch.no_grad():
        for b in args.batches:
            x = make_input(args.variant, b, device)
            for _ in range(args.warmup):
                run(args.variant, x, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                run(args.variant, x, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.repeats
            mem = None
            if device.type == "cuda":
                mem = {"device_name": torch.cuda.get_device_name(0),
                       "allocated_bytes": torch.cuda.memory_allocated(),
                       "reserved_bytes": torch.cuda.memory_reserved(),
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
            results.append({"batch": b, "ms_per_batch": dt * 1000,
                            "samples_per_sec": b / dt, "gpu_memory": mem})
    out = {"device": str(device), "dtype": "float32/complex64",
           "variant": args.variant, "results": results}
    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            f.write(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
