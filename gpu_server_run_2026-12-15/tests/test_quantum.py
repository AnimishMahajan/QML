"""Check the PyTorch simulator against PennyLane default.qubit, gate for gate."""
import itertools
import math
import sys

import numpy as np
import pennylane as qml
import torch

sys.path.insert(0, ".")
from qdml.quantum import VQC  # noqa: E402


def pl_state(v, w, q, L, every):
    dev = qml.device("default.qubit", wires=q)

    @qml.qnode(dev)
    def circ():
        for k in range(q):
            qml.RY(math.pi * v[k], wires=k)
        for l in range(L):
            for k in range(q):
                qml.RY(w[l, k, 0], wires=k)
                qml.RZ(w[l, k, 1], wires=k)
            if every or l == L - 1:
                for k in range(q - 1):
                    qml.CNOT(wires=[k, k + 1])
        return qml.state()
    return np.asarray(circ())


def test_matches_pennylane():
    torch.manual_seed(0)
    worst = 0.0
    for q, L, every in itertools.product([2, 4, 6, 8], [1, 2, 3], [True, False]):
        m = VQC(q, L, every)
        with torch.no_grad():
            m.weights.uniform_(-math.pi, math.pi)
        v = torch.rand(3, q) * 2 - 1
        st = m(v).detach().numpy()
        for i in range(3):
            ref = pl_state(v[i].numpy().astype(np.float64), m.weights.detach().numpy().astype(np.float64), q, L, every)
            worst = max(worst, np.abs(st[i] - ref).max())
        z = m.readout(m(v)).detach().numpy()
        zs = np.array([[ (np.abs(pl_state(v[i].numpy(), m.weights.detach().numpy(), q, L, every))**2
                          * (1 - 2 * ((np.arange(2**q) >> (q-1-k)) & 1))).sum() for k in range(q)] for i in range(3)])
        worst = max(worst, np.abs(z - zs).max())
    print("max abs difference vs PennyLane:", worst)
    assert worst < 1e-5  # complex64


def test_fidelity_and_grad():
    m = VQC(6, 2)
    v = (torch.rand(5, 6) * 2 - 1).requires_grad_()
    s = m(v)
    F = VQC.fidelity(s, s)
    assert torch.allclose(torch.diagonal(F), torch.ones(5), atol=1e-5)
    assert (F <= 1 + 1e-5).all() and (F >= 0).all()
    F.sum().backward()
    assert v.grad is not None and m.weights.grad is not None and torch.isfinite(v.grad).all()


if __name__ == "__main__":
    test_matches_pennylane()
    test_fidelity_and_grad()
    print("ok")
