"""Per-batch physics inference benchmark. FP32, single GPU or CPU.

Usage: python benchmark.py --device auto --batches 1 8 32 128 512 --out benchmark.json
GPU memory fields are null without CUDA; no numbers are fabricated.
"""
import argparse, json, time
import torch
from takeo_attn.model import TakeoAttention, resolve_device, ensure_fp32

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', default='takeo-attn-physics.pt')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--batches', type=int, nargs='+', default=[1, 8, 32, 128, 512])
    p.add_argument('--seq-len', type=int, default=64)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--repeats', type=int, default=50)
    p.add_argument('--out')
    args = p.parse_args()
    device = resolve_device(args.device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ensure_fp32(TakeoAttention(**ck['config']))
    model.load_state_dict(ck['model']); model.to(device); model.eval()
    state_dim = ck['config'].get('state_dim', 4)
    results = []
    with torch.no_grad():
        for b in args.batches:
            x = torch.randn(b, args.seq_len, state_dim, device=device, dtype=torch.float32)
            for _ in range(args.warmup):
                model(x, task='physics')
            if device.type == 'cuda':
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(args.repeats):
                model(x, task='physics')
            if device.type == 'cuda':
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.repeats
            mem = None
            if device.type == 'cuda':
                mem = {'device_name': torch.cuda.get_device_name(0),
                       'allocated_bytes': torch.cuda.memory_allocated(),
                       'reserved_bytes': torch.cuda.memory_reserved(),
                       'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
            results.append({'batch': b, 'seq_len': args.seq_len,
                            'ms_per_batch': dt * 1000,
                            'samples_per_sec': b / dt,
                            'states_per_sec': b * args.seq_len / dt,
                            'gpu_memory': mem})
    out = {'device': str(device), 'dtype': 'float32', 'task': 'physics', 'results': results}
    print(json.dumps(out, indent=2))
    if args.out:
        open(args.out, 'w').write(json.dumps(out, indent=2) + '\n')

if __name__ == '__main__':
    main()
