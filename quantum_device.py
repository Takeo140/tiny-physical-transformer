"""Torch CPU / NVIDIA CUDA path for the discrete quantum-computation models.

The NumPy modules (``quantum_discrete.py``, ``quantum_trained.py``,
``quantum_efficient.py``, ``quantum_dual.py`` / ``quantum_generative.py``)
remain the reference implementation and are unchanged.  This module
reproduces exactly the same circuit -- 8 qubits, Ry data re-uploading over
4 layers, CNOT ring, Z-basis measurement -- with PyTorch tensors so it can
run on a single NVIDIA GPU:

- ``--device auto`` semantics via :func:`resolve_device`: ``cuda:0`` when
  CUDA is available, otherwise CPU; explicit ``cuda`` errors when no
  NVIDIA GPU is present.  Single GPU only, no distributed/DataParallel.
- Baseline precision: statevector ``complex64``, angles/features/readout
  ``float32`` (no autocast, no half precision).  The NumPy reference uses
  ``complex128``/``float64``, so outputs agree to float32 tolerance, not
  bit-exactly.
- Differentiable with respect to ``scale``/``shift`` (and angles) when
  they are torch tensors requiring grad, so the trained/efficient angle
  learning can also run through autograd on GPU.

Measurement forms, matching the NumPy modules:
- ``"ring"``: 8 Z expectations + 8 ring ZZ expectations -> 16 features
  (``quantum_discrete.quantum_features``, ``quantum_trained.forward``).
- ``"pairwise"``: 8 Z + all 28 pairwise ZZ -> 36 features
  (``quantum_efficient.forward``, used by the dual/generative models).

Licensed under the Apache License, Version 2.0.  See ``LICENSE``.
"""
import math

import numpy as np
import torch

N_QUBITS = 8
DIM = 2 ** N_QUBITS
LAYERS = 4


def resolve_device(name="auto"):
    """'auto' -> cuda:0 if available else cpu; 'cuda' errors without a GPU."""
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested (--device cuda) but no NVIDIA GPU is available")
        return torch.device("cuda:0")
    raise ValueError(f"unknown device {name!r}; use auto, cpu or cuda")


def _as_float32(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


_SIGN_CACHE = {}
_PERM_CACHE = {}
_WEIGHTS_CACHE = {}


def _load_weights(path):
    if path not in _WEIGHTS_CACHE:
        with np.load(path) as w:
            _WEIGHTS_CACHE[path] = {k: w[k] for k in w.files}
    return _WEIGHTS_CACHE[path]


def _sign_matrix(measurement, device):
    key = (measurement, str(device))
    if key in _SIGN_CACHE:
        return _SIGN_CACHE[key]
    rows = []
    for q in range(N_QUBITS):
        rows.append([1.0 if not ((b >> (N_QUBITS - 1 - q)) & 1) else -1.0
                     for b in range(DIM)])
    if measurement == "ring":
        pairs = [(q, (q + 1) % N_QUBITS) for q in range(N_QUBITS)]
    elif measurement == "pairwise":
        pairs = [(q, t) for q in range(N_QUBITS) for t in range(q + 1, N_QUBITS)]
    else:
        raise ValueError(f"unknown measurement {measurement!r}; use ring or pairwise")
    for q, t in pairs:
        rows.append([rows[q][b] * rows[t][b] for b in range(DIM)])
    mat = torch.tensor(rows, dtype=torch.float32, device=device)
    _SIGN_CACHE[key] = mat
    return mat


def _cnot_perms(device):
    """Permutation index per control qubit, identical to quantum_discrete.PERM."""
    if str(device) in _PERM_CACHE:
        return _PERM_CACHE[str(device)]
    perms = []
    for q in range(N_QUBITS):
        t = (q + 1) % N_QUBITS
        perm = np.arange(DIM)
        for basis in range(DIM):
            if (basis >> (N_QUBITS - 1 - q)) & 1:
                perm[basis ^ (1 << (N_QUBITS - 1 - t))] = basis
        perms.append(torch.tensor(perm, dtype=torch.long, device=device))
    _PERM_CACHE[str(device)] = perms
    return perms


def default_scale_shift(device):
    """Fixed-circuit angles of quantum_discrete / dual / generative."""
    scale = torch.arange(1, LAYERS + 1, dtype=torch.float32,
                         device=device).unsqueeze(1).repeat(1, N_QUBITS)
    shift = torch.zeros(LAYERS, N_QUBITS, dtype=torch.float32, device=device)
    return scale, shift


def statevector_torch(angles, scale=None, shift=None, device="auto"):
    """Exact statevector, complex64, shape (DIM, N).

    angles: (N, 8) base angles (NumPy array or torch tensor).
    scale/shift: (LAYERS, 8); defaults are the fixed circuit
    (scale = layer + 1, shift = 0), as in quantum_discrete.
    """
    dev = resolve_device(device) if isinstance(device, str) else device
    ang = _as_float32(angles, dev)
    if ang.ndim != 2 or ang.shape[1] != N_QUBITS:
        raise ValueError(f"angles must have shape (N, {N_QUBITS}), got {tuple(ang.shape)}")
    if scale is None or shift is None:
        d_scale, d_shift = default_scale_shift(dev)
        scale = d_scale if scale is None else scale
        shift = d_shift if shift is None else shift
    scale = _as_float32(scale, dev)
    shift = _as_float32(shift, dev)
    n = ang.shape[0]
    psi = torch.zeros(DIM, n, dtype=torch.complex64, device=dev)
    psi[0] = 1.0
    perms = _cnot_perms(dev)
    for layer in range(LAYERS):
        for q in range(N_QUBITS):
            a = scale[layer, q] * ang[:, q] + shift[layer, q]  # (N,) float32
            p = psi.reshape([2] * N_QUBITS + [n])
            p = torch.movedim(p, q, 0).reshape(2, -1, n)
            c = torch.cos(a / 2).to(torch.complex64)
            s = torch.sin(a / 2).to(torch.complex64)
            top = c[None, :] * p[0] - s[None, :] * p[1]
            bot = s[None, :] * p[0] + c[None, :] * p[1]
            p2 = torch.stack([top, bot]).reshape([2] + [2] * (N_QUBITS - 1) + [n])
            psi = torch.movedim(p2, 0, q).reshape(DIM, n)
        for q in range(N_QUBITS):
            psi = psi.index_select(0, perms[q])
    return psi


def quantum_features_torch(angles, scale=None, shift=None,
                           measurement="pairwise", device="auto"):
    """Z / ZZ expectation features, float32: (N, 16) ring or (N, 36) pairwise."""
    dev = resolve_device(device) if isinstance(device, str) else device
    psi = statevector_torch(angles, scale, shift, dev)
    prob = psi.abs() ** 2  # (DIM, N) float32
    return (_sign_matrix(measurement, dev) @ prob).t()


def augment_torch(feats, x):
    """Hybrid readout input [F, X, X^2, F^2, 1], as quantum_efficient.augment."""
    dev = feats.device
    x = _as_float32(x, dev)
    ones = torch.ones(len(x), 1, dtype=torch.float32, device=dev)
    return torch.cat([feats, x, x ** 2, feats ** 2, ones], dim=1)


# variant -> (weights file, measurement, angle-normaliser key or None)
_PHYSICAL_VARIANTS = {
    "discrete": ("quantum_discrete_weights.npz", "ring", "scale"),
    "trained": ("quantum_trained_weights.npz", "ring", "xscale"),
    "efficient": ("quantum_efficient_weights.npz", "pairwise", "xscale"),
}


def physical_predict_torch(windows, variant="efficient", weights_path=None,
                           device="auto"):
    """Next-state delta (N, 4) float32 from (N, 16) two-state windows.

    Uses the saved NumPy weights unchanged (cast to float32); variant is
    one of discrete / trained / efficient.
    """
    if variant not in _PHYSICAL_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use {sorted(_PHYSICAL_VARIANTS)}")
    default_path, measurement, norm_key = _PHYSICAL_VARIANTS[variant]
    dev = resolve_device(device) if isinstance(device, str) else device
    weights = _load_weights(weights_path or default_path)
    x = _as_float32(windows, dev)
    if x.ndim != 2 or x.shape[1] != 16:
        raise ValueError(f"windows must have shape (N, 16), got {tuple(x.shape)}")
    norm = _as_float32(weights[norm_key][:8], dev)
    angles = torch.tanh((x[:, :8] + x[:, 8:]) / norm) * math.pi
    if variant == "discrete":
        feats = quantum_features_torch(angles, measurement=measurement, device=dev)
    else:
        feats = quantum_features_torch(
            angles, scale=weights["scale"], shift=weights["shift"],
            measurement=measurement, device=dev)
    readout = _as_float32(weights["W"], dev)
    return augment_torch(feats, x) @ readout


def generative_logits_torch(context_ids, weights_path="quantum_dual_weights.npz",
                            device="auto"):
    """Next-character logits (N, vocab) float32 from (N, 8) context ids.

    Same form as quantum_dual.py / quantum_generative.py: fixed circuit,
    pairwise measurement, [F, F^2, one-hot context, 1] ridge readout.
    Pass weights_path='quantum_generative_weights.npz' in the
    tiny-english-transformer repository.
    """
    dev = resolve_device(device) if isinstance(device, str) else device
    readout_np = _load_weights(weights_path)["W"]
    vocab = readout_np.shape[1]
    ids = torch.as_tensor(np.asarray(context_ids), dtype=torch.long, device=dev) \
        if not isinstance(context_ids, torch.Tensor) \
        else context_ids.to(device=dev, dtype=torch.long)
    if ids.ndim != 2 or ids.shape[1] != N_QUBITS:
        raise ValueError(f"context_ids must have shape (N, {N_QUBITS}), "
                         f"got {tuple(ids.shape)}")
    angles = (ids.to(torch.float32) / vocab) * (2 * math.pi) - math.pi
    feats = quantum_features_torch(angles, measurement="pairwise", device=dev)
    one_hot = torch.nn.functional.one_hot(ids, num_classes=vocab) \
        .to(torch.float32).reshape(len(ids), -1)
    ones = torch.ones(len(ids), 1, dtype=torch.float32, device=dev)
    xf = torch.cat([feats, feats ** 2, one_hot, ones], dim=1)
    return xf @ _as_float32(readout_np, dev)
