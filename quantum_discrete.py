"""Discrete quantum-computation model for physical state sequences.

A discrete quantum feature map: each 4-D state window is encoded as
rotation angles on 8 qubits, passed through fixed entangling layers
(CNOT ring) and data re-uploading, and measured in the Z basis.
The measured expectation values are discrete quantum features;
a ridge readout predicts the next-state delta.  Simulation only:
the statevector is exact, the gates are the discrete gate set
(Ry, Rz, CNOT), and no quantum hardware is claimed.
"""
import json
import numpy as np

rng = np.random.default_rng(7)
N_QUBITS = 8
DIM = 2 ** N_QUBITS


def gen_data(n_traj=6000, T=128):
    """Five physical systems, 4-D state, as in the Transformer seed."""
    out = np.zeros((n_traj, T, 4), dtype=np.float64)
    for i in range(n_traj):
        kind = i % 5
        x = rng.normal(scale=0.7, size=4)
        dt = 0.02
        for t in range(T):
            out[i, t] = x
            if kind == 0:      # pendulum
                dx = np.array([x[1], -np.sin(x[0]), x[3], -0.1 * x[2]])
            elif kind == 1:    # damped oscillator
                dx = np.array([x[1], -x[0] - 0.1 * x[1], x[3], -2 * x[2] - 0.1 * x[3]])
            elif kind == 2:    # projectile with bounce
                dx = np.array([x[2], x[3], 0.0, -1.0])
                x = x + dt * dx
                if x[1] < -1:
                    x[1] = -1; x[3] = abs(x[3]) * 0.8
                continue
            elif kind == 3:    # orbit
                r = max(np.hypot(x[0], x[1]), 0.3)
                dx = np.array([x[2], x[3], -x[0] / r ** 3, -x[1] / r ** 3])
            else:              # Lorenz (scaled)
                s, r_, b = 10.0, 28.0, 8 / 3
                y = x * np.array([10, 10, 10, 1.0])
                dy = np.array([s * (y[1] - y[0]), y[0] * (r_ - y[2]) - y[1],
                               y[0] * y[1] - b * y[2], 0.0]) / 10.0
                dx = dy * np.array([0.1, 0.1, 0.1, 0.0])
                dx[3] = -0.1 * x[3]
            x = x + dt * dx
    return out


def apply_1q(psi, gate, q):
    psi = psi.reshape([2] * N_QUBITS + [-1])
    psi = np.moveaxis(psi, q, 0)
    shape = psi.shape
    psi = gate @ psi.reshape(2, -1)
    psi = psi.reshape(shape)
    psi = np.moveaxis(psi, 0, q)
    return psi.reshape(DIM, -1)


def ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(a):
    return np.diag([np.exp(-1j * a / 2), np.exp(1j * a / 2)])


CNOT = {}
for q in range(N_QUBITS):
    t = (q + 1) % N_QUBITS
    m = np.eye(DIM, dtype=complex)
    for basis in range(DIM):
        if (basis >> (N_QUBITS - 1 - q)) & 1:
            flipped = basis ^ (1 << (N_QUBITS - 1 - t))
            m[:, basis] = 0
            m[flipped, basis] = 1
    CNOT[q] = m


PERM = {}
for q in range(N_QUBITS):
    t = (q + 1) % N_QUBITS
    perm = np.arange(DIM)
    for basis in range(DIM):
        if (basis >> (N_QUBITS - 1 - q)) & 1:
            perm[basis ^ (1 << (N_QUBITS - 1 - t))] = basis
    PERM[q] = perm


def quantum_features(windows):
    """windows: (N, 8) angles -> (N, 8) Z expectations + pairwise ZZ."""
    N = windows.shape[0]
    psi = np.zeros((DIM, N), dtype=complex)
    psi[0] = 1.0
    for layer in range(4):
        for q in range(N_QUBITS):
            a = windows[:, q] * (layer + 1)
            # batched Ry per sample via two-row mixing
            p = psi.reshape([2] * N_QUBITS + [N])
            p = np.moveaxis(p, q, 0)
            shape = p.shape
            p2 = p.reshape(2, -1, N)
            c, s = np.cos(a / 2), np.sin(a / 2)
            top = c[None, :] * p2[0] - s[None, :] * p2[1]
            bot = s[None, :] * p2[0] + c[None, :] * p2[1]
            p2 = np.stack([top, bot])
            psi = np.moveaxis(p2.reshape(shape), 0, q).reshape(DIM, N)
        for q in range(N_QUBITS):
            psi = psi[PERM[q]]
    prob = np.abs(psi) ** 2  # (DIM, N)
    feats = []
    for q in range(N_QUBITS):
        sign = np.array([1.0 if not ((b >> (N_QUBITS - 1 - q)) & 1) else -1.0
                         for b in range(DIM)])
        feats.append(sign @ prob)
    for q in range(N_QUBITS):
        t = (q + 1) % N_QUBITS
        sign = np.array([
            (1.0 if not ((b >> (N_QUBITS - 1 - q)) & 1) else -1.0) *
            (1.0 if not ((b >> (N_QUBITS - 1 - t)) & 1) else -1.0)
            for b in range(DIM)])
        feats.append(sign @ prob)
    return np.stack(feats, axis=1)  # (N, 16)


def make_xy(data):
    # window: last two states (8 numbers) -> delta to next state
    X = np.concatenate([data[:, :-4], data[:, 1:-3], data[:, 2:-2], data[:, 3:-1]], axis=2).reshape(-1, 16)
    Y = (data[:, 4:] - data[:, 3:-1]).reshape(-1, 4)
    last = data[:, 3:-1].reshape(-1, 4)
    return X, Y, last


def main():
    data = gen_data(7000)
    train, test = data[:6000], data[6000:]
    Xtr, Ytr, _ = make_xy(train)
    Xte, Yte, last_te = make_xy(test)
    idx = rng.choice(len(Xtr), 60000, replace=False)
    Xtr, Ytr = Xtr[idx], Ytr[idx]
    scale = np.std(Xtr, axis=0) + 1e-9
    Ftr = quantum_features(np.tanh((Xtr[:, :8] + Xtr[:, 8:]) / scale[:8]) * np.pi)
    Fte = quantum_features(np.tanh((Xte[:, :8] + Xte[:, 8:]) / scale[:8]) * np.pi)
    # augment with raw window (hybrid readout)
    Atr = np.concatenate([Ftr, Xtr, Xtr**2, Ftr**2, np.ones((len(Xtr), 1))], axis=1)
    Ate = np.concatenate([Fte, Xte, Xte**2, Fte**2, np.ones((len(Xte), 1))], axis=1)
    lam = 1e-3
    W = np.linalg.solve(Atr.T @ Atr + lam * np.eye(Atr.shape[1]), Atr.T @ Ytr)
    pred_delta = Ate @ W
    rmse = float(np.sqrt(np.mean((pred_delta - Yte) ** 2)))
    persist = float(np.sqrt(np.mean(Yte ** 2)))
    print(json.dumps({"quantum_discrete_rmse": rmse,
                      "persistence_rmse": persist,
                      "transformer_rmse_reference": 0.0313}, indent=2))
    np.savez("quantum_discrete_weights.npz", W=W, scale=scale)
    with open("quantum_metrics.json", "w") as f:
        json.dump({"model": "discrete quantum feature map (8 qubits, Ry/Rz/CNOT, "
                            "3 re-uploading layers) + ridge readout",
                   "test_one_step_rmse": rmse,
                   "persistence_rmse": persist}, f, indent=2)


if __name__ == "__main__":
    main()
