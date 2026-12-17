"""Batched, differentiable, exact state-vector simulator (pure PyTorch) for q <= 10 qubits.

Convention: wire 0 is the most significant bit of the basis index (same as PennyLane).
Circuit (spec section 5, with F1: entangle inside every layer):
    |phi(v)> = prod_k RY(pi * v_k)|0>            angle encoding, v in [-1, 1]
    U_L      = L x { RY(a_lk) RZ(b_lk) on every wire, then CNOT(k, k+1) chain }
    read-out z_k = <Z_k>
Similarity: fidelity |<psi_i|psi_j>|^2 (exact).
"""
import math

import torch
import torch.nn as nn


def _apply_1q(state, gate, wire, q):
    """state (B, 2^q) complex; gate (2,2) or (B,2,2) complex."""
    B = state.shape[0]
    s = state.reshape(B, 2 ** wire, 2, 2 ** (q - wire - 1))
    if gate.dim() == 2:
        s = torch.einsum("ij,bajc->baic", gate, s)
    else:
        s = torch.einsum("bij,bajc->baic", gate, s)
    return s.reshape(B, 2 ** q)


def ry(theta):
    """theta (...) real -> (..., 2, 2) complex."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    m = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return m.to(torch.complex64)


def rz(theta):
    e = torch.exp(-0.5j * theta.to(torch.complex64))
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def cnot_perm(c, t, q):
    idx = torch.arange(2 ** q)
    cb = (idx >> (q - 1 - c)) & 1
    return torch.where(cb == 1, idx ^ (1 << (q - 1 - t)), idx)


class VQC(nn.Module):
    def __init__(self, n_qubits=6, n_layers=2, entangle_every_layer=True, angle_scale=math.pi):
        super().__init__()
        self.q, self.L, self.every = n_qubits, n_layers, entangle_every_layer
        self.scale = angle_scale
        self.weights = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits, 2))
        q = n_qubits
        perm = torch.arange(2 ** q)
        for k in range(q - 1):
            perm = perm[cnot_perm(k, k + 1, q)]  # composed chain: new[i] = old[perm[i]]
        self.register_buffer("chain_perm", perm, persistent=False)
        idx = torch.arange(2 ** q)
        zsign = torch.stack([1 - 2 * ((idx >> (q - 1 - k)) & 1) for k in range(q)], 1).float()
        self.register_buffer("zsign", zsign, persistent=False)  # (2^q, q)

    def _chain(self, state):
        return state[:, self.chain_perm]

    def forward(self, v):
        """v (B, q) in [-1, 1] -> state (B, 2^q) complex64."""
        v = v.float()
        B, q = v.shape[0], self.q
        state = torch.zeros(B, 2 ** q, dtype=torch.complex64, device=v.device)
        state[:, 0] = 1
        enc = ry(self.scale * v)  # (B, q, 2, 2)
        for k in range(q):
            state = _apply_1q(state, enc[:, k], k, q)
        for l in range(self.L):
            for k in range(q):
                state = _apply_1q(state, ry(self.weights[l, k, 0]), k, q)
                state = _apply_1q(state, rz(self.weights[l, k, 1]), k, q)
            if self.every or l == self.L - 1:
                state = self._chain(state)
        return state

    def readout(self, state):
        return (state.abs() ** 2) @ self.zsign  # (B, q) = <Z_k>

    @staticmethod
    def fidelity(a, b):
        """a (N, D), b (M, D) complex -> (N, M) |<a|b>|^2."""
        return (a.conj() @ b.T).abs() ** 2

    def resources(self):
        n2q = (self.q - 1) * (self.L if self.every else 1)
        return dict(qubits=self.q, layers=self.L, quantum_params=self.weights.numel(),
                    two_qubit_gates=n2q, depth_estimate=1 + self.L * 2 + n2q)
