# tiny-physical-transformer

A small open-weight causal Transformer for physical state-sequence prediction.

State sequences are treated as information; the process or law is inferred
from context, and the model predicts the next state. This is the Transformer
counterpart of tiny-physical-ai, fine-tuned separately for physics from the
joint TAKEO-ATTN checkpoint.

## Included open weights

- Checkpoint: `takeo-attn-physics.pt` (682,581 parameters)
- Architecture: causal Transformer, d_model 128, 4 heads, 3 layers
- Training data: 6,000 simulated trajectories across five systems
  (pendulum, damped oscillator, projectile, planetary orbit, Lorenz)
- Evaluation: 1,000 held-out trajectories
- One-step test RMSE: 0.0313 (persistence baseline: 0.0392)

## Run

```bash
python -m pip install torch numpy
python run_dual.py --checkpoint takeo-attn-physics.pt --physics-csv history.csv
```

`history.csv` contains one four-dimensional state vector per row.

## Fine-tune

Prepare an NPZ file with `train` and `test` arrays shaped
`(trajectories, time, 4)`, then run:

```bash
python train_single.py --task physics --physics-data data.npz \
  --init takeo-attn-physics.pt --steps 3000 --out my-physics.pt
```

## Limitations

This is a simulation-trained research seed, not a safety-certified controller.
Real industrial use requires fine-tuning and validation on real data.

## License

Apache License 2.0. See `LICENSE`.

## Discrete quantum-computation variant

`quantum_discrete.py` is an advanced form of the same seed: the state
window is encoded as rotation angles on 8 qubits and passed through a
discrete gate circuit (Ry, Rz, CNOT ring, 4 data re-uploading layers),
measured in the Z basis, with a ridge readout predicting the next-state
delta. Exact statevector simulation only; no quantum hardware is claimed.
Weights: `quantum_discrete_weights.npz`. Metrics: `quantum_metrics.json`
(one-step RMSE 0.0517 against persistence 0.0564 on its simulated test
set; the Transformer checkpoint above remains the stronger predictor).

`quantum_trained.py` learns the circuit angles themselves by exact
adjoint gradient through the statevector, jointly with the readout:
one-step RMSE 0.0514 (from 0.0517 fixed-circuit, tuned) on the same simulated
test set. Weights: `quantum_trained_weights.npz`; metrics:
`quantum_trained_metrics.json`.

`quantum_efficient.py` keeps the same circuit parameters and enriches
only the measurement form (all pairwise ZZ expectations): one-step
RMSE 0.0513. Performance from form, not from parameter count.
Weights: `quantum_efficient_weights.npz`; metrics:
`quantum_efficient_metrics.json`.

`quantum_dual.py` is the dual form: the same discrete quantum
circuit serves physical AI (above) and generative AI (character
generation, next-character accuracy 0.336 on the tiny-english-lm
corpus). One form, both. Weights: `quantum_dual_weights.npz`;
metrics and a generated sample: `quantum_dual_metrics.json`.

## GPU support

CPU / NVIDIA CUDA auto-switch on a single GPU, FP32 baseline
(no autocast or half precision). `--device auto` (default) uses
`cuda:0` when available, otherwise CPU; `--device cuda` errors
explicitly when no NVIDIA GPU is present. Applies to inference
(`run_dual.py`), training (`train_single.py`), and benchmarking:

```bash
python run_dual.py --checkpoint takeo-attn-physics.pt --physics-csv history.csv --device auto
python train_single.py --task physics --physics-data data.npz \
  --init takeo-attn-physics.pt --steps 3000 --out my-physics.pt --device auto
python benchmark.py --device auto --batches 1 8 32 128 512 --out benchmark.json
```

`benchmark.py` reports per-batch inference speed and, on CUDA,
GPU memory (allocated / reserved / peak). CPU/GPU output
comparison is covered by `tests/test_device.py` (skipped without
a GPU).

### Virtual GPU benchmark (estimate, not measured)

> **Virtual estimate only — not measured on real NVIDIA hardware.**
> CPU anchor measured on a shared VM (batch 32, seq 64: about
> 243 samples/sec); GPU figures are theoretical estimates assuming
> FP32 eager execution, inputs resident on GPU, ~77 MFLOP per
> 64-state sequence, and kernel-launch overhead at small batches.
> Run `python benchmark.py --device cuda` on a GPU machine for
> real numbers.

| Batch (seq 64) | RTX 4060-class est. samples/sec | RTX 4090-class est. samples/sec |
|---:|---:|---:|
| 1 | 500–2,000 | 500–2,000 |
| 8 | 4,000–14,000 | 4,000–14,000 |
| 32 | 6,000–20,000 | 7,000–24,000 |
| 128 | 7,000–24,000 | 9,000–34,000 |
| 512 | 8,000–28,000 | 14,000–50,000 |

Estimated GPU memory for inference: about 0.5–1.0 GiB total
(weights ~2.6 MiB; CUDA context and activations dominate).
