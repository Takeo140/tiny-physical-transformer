"""CPU/GPU comparison for the quantum torch path vs the NumPy reference.

Licensed under the Apache License, Version 2.0.  See ``LICENSE``.
"""
import os
import sys

import numpy as np
import pytest
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # saved-weight paths are repo-relative

import quantum_device as qd
from quantum_discrete import quantum_features
from quantum_efficient import forward as efficient_forward
from quantum_trained import forward as trained_forward

rng = np.random.default_rng(0)
ANG = rng.uniform(-3, 3, (64, 8))
SCALE = rng.normal(size=(4, 8))
SHIFT = rng.normal(scale=0.3, size=(4, 8))


def test_resolve_cpu_and_auto():
    assert qd.resolve_device("cpu").type == "cpu"
    assert qd.resolve_device("auto").type in ("cpu", "cuda")


def test_cuda_explicit_without_gpu():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            qd.resolve_device("cuda")


def test_precision_baseline():
    psi = qd.statevector_torch(ANG, device="cpu")
    assert psi.dtype == torch.complex64
    feats = qd.quantum_features_torch(ANG, device="cpu")
    assert feats.dtype == torch.float32 and feats.shape == (64, 36)


@pytest.mark.parametrize("measurement,reference", [
    ("ring", lambda: quantum_features(ANG)),
    ("pairwise", lambda: efficient_forward(
        ANG, np.tile(np.arange(1, 5, dtype=float)[:, None], (1, 8)),
        np.zeros((4, 8)))[0]),
])
def test_fixed_circuit_matches_numpy(measurement, reference):
    got = qd.quantum_features_torch(ANG, measurement=measurement,
                                    device="cpu").numpy()
    # NumPy reference is complex128/float64; torch path is complex64/float32.
    assert np.allclose(got, reference(), rtol=1e-4, atol=2e-5)


@pytest.mark.parametrize("measurement,forward", [
    ("ring", trained_forward), ("pairwise", efficient_forward)])
def test_trained_angles_match_numpy(measurement, forward):
    got = qd.quantum_features_torch(ANG, SCALE, SHIFT, measurement,
                                    "cpu").numpy()
    assert np.allclose(got, forward(ANG, SCALE, SHIFT)[0],
                       rtol=1e-4, atol=2e-5)


def test_gradient_wrt_scale_shift():
    scale = torch.tensor(SCALE, dtype=torch.float32, requires_grad=True)
    shift = torch.tensor(SHIFT, dtype=torch.float32, requires_grad=True)
    qd.quantum_features_torch(ANG, scale, shift, "pairwise", "cpu").sum().backward()
    assert torch.isfinite(scale.grad).all() and torch.isfinite(shift.grad).all()


@pytest.mark.parametrize("variant", ["discrete", "trained", "efficient"])
def test_physical_predict_saved_weights(variant):
    x = rng.normal(size=(8, 16))
    y = qd.physical_predict_torch(x, variant=variant, device="cpu")
    assert y.shape == (8, 4) and y.dtype == torch.float32
    assert torch.isfinite(y).all()


def test_dual_logits_saved_weights():
    ids = rng.integers(0, 81, (8, 8))
    logits = qd.generative_logits_torch(ids, "quantum_dual_weights.npz", "cpu")
    assert logits.shape == (8, 81) and torch.isfinite(logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no NVIDIA GPU")
def test_cpu_gpu_output_match():
    cpu = qd.quantum_features_torch(ANG, SCALE, SHIFT, "pairwise", "cpu")
    gpu = qd.quantum_features_torch(ANG, SCALE, SHIFT, "pairwise", "cuda")
    assert gpu.is_cuda and gpu.dtype == torch.float32
    assert torch.allclose(cpu, gpu.cpu(), rtol=1e-4, atol=1e-5)
    x = rng.normal(size=(8, 16))
    a = qd.physical_predict_torch(x, variant="efficient", device="cpu")
    b = qd.physical_predict_torch(x, variant="efficient", device="cuda")
    assert torch.allclose(a, b.cpu(), rtol=1e-4, atol=1e-5)
