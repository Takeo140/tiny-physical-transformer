"""Trainable discrete quantum model: angle learning by adjoint gradient.

Same discrete gate circuit as quantum_discrete.py (8 qubits, Ry encoding,
CNOT ring, 4 re-uploading layers), but the encoding angles carry trainable
per-layer scales and shifts, learned by exact adjoint (backpropagation
through the statevector) together with the ridge-style readout.
"""
import json
import numpy as np
from quantum_discrete import gen_data, make_xy, N_QUBITS, DIM, PERM

rng = np.random.default_rng(11)
LAYERS = 4


def signs():
    S = []
    for q in range(N_QUBITS):
        S.append(np.array([1.0 if not ((b >> (N_QUBITS - 1 - q)) & 1) else -1.0
                           for b in range(DIM)]))
    for q in range(N_QUBITS):
        for t in range(q + 1, N_QUBITS):
            S.append(S[q] * S[t])
    return np.stack(S)  # (16, DIM)


SIGN = signs()


def forward(Xang, scale, shift):
    """Xang (N,8) base angles; scale/shift (LAYERS,8). Returns feats, cache."""
    N = Xang.shape[0]
    psi = np.zeros((DIM, N), dtype=complex)
    psi[0] = 1.0
    cache = []
    for layer in range(LAYERS):
        for q in range(N_QUBITS):
            a = scale[layer, q] * Xang[:, q] + shift[layer, q]
            p = psi.reshape([2] * N_QUBITS + [N])
            p = np.moveaxis(p, q, 0).reshape(2, -1, N)
            cache.append((layer, q, a, p.copy()))
            c, s = np.cos(a / 2), np.sin(a / 2)
            top = c[None, :] * p[0] - s[None, :] * p[1]
            bot = s[None, :] * p[0] + c[None, :] * p[1]
            p2 = np.stack([top, bot]).reshape([2] + [2] * (N_QUBITS - 1) + [N])
            psi = np.moveaxis(p2, 0, q).reshape(DIM, N)
        for q in range(N_QUBITS):
            psi = psi[PERM[q]]
    prob = np.abs(psi) ** 2
    feats = (SIGN @ prob).T  # (N,16)
    return feats, psi, cache


def backward(dfeats, psi, cache, Xang):
    """Gradient wrt scale/shift given dL/dfeats (N,16)."""
    N = Xang.shape[0]
    dprob = SIGN.T @ dfeats.T  # (DIM,N)
    dpsi = 2 * dprob * psi.conjugate()  # dL/dpsi* convention below
    # We propagate g = dL/dpsi* ; for linear psi' = U psi, g = U^dagger g'
    g = dpsi
    dscale = np.zeros((LAYERS, N_QUBITS))
    dshift = np.zeros((LAYERS, N_QUBITS))
    # reverse layers
    idx = len(cache)
    for layer in reversed(range(LAYERS)):
        for q in reversed(range(N_QUBITS)):
            inv = np.empty(DIM, dtype=int)
            inv[PERM[q]] = np.arange(DIM)
            g = g[inv]
        for q in reversed(range(N_QUBITS)):
            idx -= 1
            lay, qq, a, p = cache[idx]
            assert lay == layer and qq == q
            gp = g.reshape([2] * N_QUBITS + [N])
            gp = np.moveaxis(gp, q, 0).reshape(2, -1, N)
            c, s = np.cos(a / 2), np.sin(a / 2)
            # forward: top = c p0 - s p1 ; bot = s p0 + c p1 (real c,s)
            # adjoint for g (dL/dpsi*): gp_in0 = c gp0 + s gp1 ; gp_in1 = -s gp0 + c gp1
            gin0 = c[None, :] * gp[0] + s[None, :] * gp[1]
            gin1 = -s[None, :] * gp[0] + c[None, :] * gp[1]
            # dL/da: Re sum conj(g_out) * d psi_out/da * 2? use Wirtinger:
            dtop = (-0.5 * s[None, :] * p[0] - 0.5 * c[None, :] * p[1])
            dbot = (0.5 * c[None, :] * p[0] - 0.5 * s[None, :] * p[1])
            da = np.real(np.sum(np.conj(gp[0]) * dtop + np.conj(gp[1]) * dbot, axis=0))
            dshift[layer, q] = np.sum(da)
            dscale[layer, q] = np.sum(da * Xang[:, q])
            gin = np.stack([gin0, gin1]).reshape([2] + [2] * (N_QUBITS - 1) + [N])
            g = np.moveaxis(gin, 0, q).reshape(DIM, N)
    return dscale, dshift


def augment(F, X):
    return np.concatenate([F, X, X ** 2, F ** 2, np.ones((len(X), 1))], axis=1)


def main():
    data = gen_data(7000)
    train, test = data[:6000], data[6000:]
    Xtr, Ytr, _ = make_xy(train)
    Xte, Yte, _ = make_xy(test)
    idx = rng.choice(len(Xtr), 60000, replace=False)
    Xtr, Ytr = Xtr[idx], Ytr[idx]
    xscale = np.std(Xtr, axis=0) + 1e-9
    def angles(X):
        return np.tanh((X[:, :8] + X[:, 8:]) / xscale[:8]) * np.pi
    Atr_ang, Ate_ang = angles(Xtr), angles(Xte)
    scale = np.tile(np.arange(1, LAYERS + 1, dtype=float)[:, None], (1, N_QUBITS))
    shift = np.zeros((LAYERS, N_QUBITS))
    # init readout by ridge at initial angles
    F = np.concatenate([forward(Atr_ang[i:i+4096], scale, shift)[0]
                        for i in range(0, len(Xtr), 4096)])
    A = augment(F, Xtr)
    W = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ Ytr)
    def rmse(X, Y, ang):
        se = 0.0
        for i in range(0, len(X), 4096):
            F, _, _ = forward(ang[i:i+4096], scale, shift)
            pred = augment(F, X[i:i+4096]) @ W
            se += np.sum((pred - Y[i:i+4096]) ** 2)
        return float(np.sqrt(se / Y.size))
    print("init test rmse", rmse(Xte, Yte, Ate_ang), flush=True)
    # Adam on scale/shift/W
    params = [scale, shift, W]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(26):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(Xtr), 2048):
            b = perm[i:i + 2048]
            Xb, Yb, ang = Xtr[b], Ytr[b], Atr_ang[b]
            F, psi, cache = forward(ang, scale, shift)
            A = augment(F, Xb)
            pred = A @ W
            err = pred - Yb
            dpred = 2 * err / err.size
            dW = A.T @ dpred + 1e-5 * W
            dA = dpred @ W.T
            nf = F.shape[1]
            dF = dA[:, :nf] + dA[:, nf + 32:nf + 32 + nf] * 2 * F
            dscale, dshift = backward(dF, psi, cache, ang)
            grads = [dscale / len(b), dshift / len(b), dW]
            step += 1
            for j in range(3):
                lr = 0.003 if j < 2 else 0.001
                m[j] = 0.9 * m[j] + 0.1 * grads[j]
                v[j] = 0.999 * v[j] + 0.001 * grads[j] ** 2
                mh = m[j] / (1 - 0.9 ** step)
                vh = v[j] / (1 - 0.999 ** step)
                params[j] -= lr * mh / (np.sqrt(vh) + 1e-8)
            scale, shift, W = params
        print(epoch, "test rmse", rmse(Xte, Yte, Ate_ang), flush=True)
    final = rmse(Xte, Yte, Ate_ang)
    persist = float(np.sqrt(np.mean(Yte ** 2)))
    print(json.dumps({"efficient_quantum_rmse": final, "persistence_rmse": persist}))
    np.savez("quantum_efficient_weights.npz", W=W, scale=scale, shift=shift, xscale=xscale)
    with open("quantum_efficient_metrics.json", "w") as f:
        json.dump({"model": "trainable discrete quantum circuit (8 qubits, Ry/CNOT, "
                            "4 re-uploading layers, adjoint-gradient angle learning)",
                   "test_one_step_rmse": final, "persistence_rmse": persist}, f, indent=2)


if __name__ == "__main__":
    main()
