"""Quantum dual model: physical AI and generative AI in one form.

The same discrete quantum circuit form serves both: physical state
sequences (quantum_efficient.py) and character generation here.
Context characters become rotation angles on eight qubits, the
circuit entangles them, all pairwise ZZ expectations are measured,
and a ridge readout predicts the next character.  Generation samples
from the readout.  Small, open, parameter-efficient: performance
from form, not parameter count.
"""
import json
import numpy as np
from quantum_efficient import forward, augment, LAYERS
from quantum_discrete import N_QUBITS

rng = np.random.default_rng(3)
CORPUS = "../tiny-english-lm/corpus-v2.txt"


def main():
    text = open(CORPUS, encoding="utf-8", errors="ignore").read()
    vocab = sorted(set(text))
    stoi = {c: i for i, c in enumerate(vocab)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    V = len(vocab)
    ctx = 8
    N = 60000
    starts = rng.integers(0, len(data) - ctx - 1, size=N + 5000)
    X = np.stack([data[s:s + ctx] for s in starts])
    Y = np.array([data[s + ctx] for s in starts])
    ang = (X / V) * 2 * np.pi - np.pi
    scale = np.tile(np.arange(1, LAYERS + 1, dtype=float)[:, None], (1, N_QUBITS))
    shift = np.zeros((LAYERS, N_QUBITS))
    F = np.concatenate([forward(ang[i:i+4096], scale, shift)[0]
                        for i in range(0, len(ang), 4096)])
    oh = np.eye(V)[X].reshape(len(X), -1)
    Xf = np.concatenate([F, F ** 2, oh, np.ones((len(F), 1))], axis=1)
    Yoh = np.eye(V)[Y]
    tr, te = slice(0, N), slice(N, None)
    W = np.linalg.solve(Xf[tr].T @ Xf[tr] + 1e-3 * np.eye(Xf.shape[1]),
                        Xf[tr].T @ Yoh[tr])
    pred = np.argmax(Xf[te] @ W, axis=1)
    acc = float(np.mean(pred == Y[te]))
    # generation
    seed = "The music "
    out = seed
    for _ in range(200):
        context = out[-ctx:].rjust(ctx)
        a = np.array([[(stoi.get(c, 0) / V) * 2 * np.pi - np.pi for c in context]])
        f, _, _ = forward(a, scale, shift)
        oh1 = np.eye(V)[np.array([[stoi.get(c, 0) for c in context]])].reshape(1, -1)
        xf = np.concatenate([f, f ** 2, oh1, np.ones((1, 1))], axis=1)
        logits = (xf @ W)[0]
        p = np.exp(logits - logits.max())
        p = p ** 4; p = p / p.sum()
        out += vocab[rng.choice(V, p=p)]
    print(json.dumps({"vocab": V, "next_char_accuracy": acc,
                      "sample": out}, indent=2))
    np.savez("quantum_dual_weights.npz", W=W, vocab=np.array(vocab))
    with open("quantum_dual_metrics.json", "w") as fh:
        json.dump({"model": "quantum dual: physical AI + character generation, "
                            "same discrete circuit form",
                   "vocab": V, "next_char_accuracy": acc,
                   "sample": out}, fh, indent=2)


if __name__ == "__main__":
    main()
