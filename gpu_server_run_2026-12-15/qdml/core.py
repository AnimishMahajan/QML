"""Data, model, losses and retrieval metrics for the QDML study."""
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T

from .quantum import VQC

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------------- data
def train_tf(size=224):
    return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
                      T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.1),
                      T.ToTensor(), T.Normalize(MEAN, STD)])


def eval_tf(size=224):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class Crops(Dataset):
    def __init__(self, root, df, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.imgs = [Image.open(f"{root}/{p}").convert("RGB") for p in self.df.path]  # small: cache in RAM
        self.labels = torch.tensor(self.df.label.values)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), self.labels[i], i


class PKSampler(Sampler):
    """Each batch: P classes x K samples (with replacement inside small classes)."""

    def __init__(self, labels, P, K, n_batches, seed):
        self.by = {}
        for i, y in enumerate(labels.tolist()):
            self.by.setdefault(y, []).append(i)
        self.P, self.K, self.n, self.rng = P, K, n_batches, random.Random(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        cls = list(self.by)
        for _ in range(self.n):
            batch = []
            for c in self.rng.sample(cls, self.P):
                pool = self.by[c]
                batch += self.rng.sample(pool, self.K) if len(pool) >= self.K else self.rng.choices(pool, k=self.K)
            yield batch


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """ResNet-18 -> GAP 512 -> Linear d -> L2 (x).  quantum=True adds
    P_q Linear(d,q) -> BN -> tanh (F5) -> VQC state (fidelity metric)."""

    def __init__(self, d=32, quantum=False, q=6, L=2, n_classes=6, pretrained=True, every=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        bb = torchvision.models.resnet18(weights=w)
        bb.fc = nn.Identity()
        self.backbone = bb
        self.head = nn.Linear(512, d)
        self.quantum = quantum
        if quantum:
            self.proj = nn.Linear(d, q)
            self.bn = nn.BatchNorm1d(q)
            self.vqc = VQC(q, L, entangle_every_layer=every)
            self.rel = nn.Linear(d, 1)  # AQPM reliability r_i = sigmoid(w^T x + b)
        self.cls = nn.Linear(d, n_classes)  # used only by the softmax arm

    def forward(self, x):
        h = self.backbone(x)
        xe = F.normalize(self.head(h), dim=1)
        out = {"x": xe}
        if self.quantum:
            with torch.autocast("cuda", enabled=False):
                v = torch.tanh(self.bn(self.proj(xe.float())))
                st = self.vqc(v)
                out.update(v=v, state=st, z=self.vqc.readout(st), r=torch.sigmoid(self.rel(xe.float())).squeeze(1))
        return out


def similarity(a, b, quantum):
    """a, b: embeddings (x for classical, complex states for quantum) -> (N, M) in [0,1] for quantum."""
    if quantum:
        return VQC.fidelity(a, b)
    return a @ b.T  # cosine (unit vectors)


# ----------------------------------------------------------------------------- losses
def batch_hard_triplet(D, y, margin):
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    pos = same & ~eye
    neg = ~same
    valid = pos.any(1) & neg.any(1)
    dp = torch.where(pos, D, torch.full_like(D, -1e9)).max(1).values
    dn = torch.where(neg, D, torch.full_like(D, 1e9)).min(1).values
    l = F.relu(dp - dn + margin)[valid]
    return l.mean() if l.numel() else D.sum() * 0, {"valid_frac": valid.float().mean().item()}


def aqpm_loss(state, y, r, cfg, bank=None):
    """AQPM-QDML (spec section 6, with F3 mean-normalised reliability, F4 'ambiguity' margin,
    F10 density-matrix prototypes). The sample itself is left out of its own class prototype
    (otherwise D+ is biased by F(i,i)=1)."""
    B = len(y)
    Fm = VQC.fidelity(state, state)  # (B, B)
    rt = r / r.mean().clamp_min(1e-6)
    classes = torch.unique(y)
    eye = torch.eye(B, device=y.device)
    S = torch.zeros(B, len(classes), device=y.device)
    for ci, c in enumerate(classes):
        m = (y == c).float()
        W = (rt * m)[None, :].expand(B, B) * (1 - eye)  # leave-one-out weights per row
        S[:, ci] = (Fm * W).sum(1) / W.sum(1).clamp_min(1e-6)
    D = 1 - S
    own = (y[:, None] == classes[None, :])
    has_other = (~own).any(1)
    Dp = D[own]  # one per row
    Dn = torch.where(own, torch.full_like(D, 1e9), D).min(1).values
    Shard = torch.where(own, torch.full_like(S, -1e9), S).max(1).values
    if cfg["margin_form"] == "ambiguity":
        mi = cfg["m0"] + cfg["gamma"] * Shard
    elif cfg["margin_form"] == "brief":
        mi = cfg["m0"] + cfg["gamma"] * (1 - Shard)
    else:
        mi = torch.full_like(Shard, cfg["m0"])
    hinge = F.relu(Dp - Dn + mi)
    l_aqpm = (rt * hinge)[has_other].mean()
    l_compact = (rt * Dp).mean()
    # prototype separation on batch density matrices: d = 1 - Tr(rho_c rho_k) / sqrt(Tr rho_c^2 Tr rho_k^2)
    rhos = []
    for c in classes:
        m = y == c
        w = rt[m] / rt[m].sum()
        s = state[m]
        rhos.append((s.T * w.to(s.dtype)) @ s.conj())  # sum w |psi><psi|  (2^q, 2^q)
    R = torch.stack(rhos)
    G = torch.einsum("aij,bji->ab", R, R).real
    dn = torch.sqrt(torch.diagonal(G)[:, None] * torch.diagonal(G)[None, :]).clamp_min(1e-9)
    dproto = 1 - G / dn
    off = ~torch.eye(len(classes), dtype=torch.bool, device=y.device)
    l_sep = F.relu(cfg["m_p"] - dproto[off]).mean() if off.any() else state.real.sum() * 0
    l_r = (r.mean() - cfg["r_star"]) ** 2
    loss = l_aqpm + cfg["lambda_p"] * (l_compact + cfg["lambda_sep"] * l_sep) + cfg["lambda_r"] * l_r
    if bank is not None:
        bank.update(classes, R.detach())
    return loss, dict(l_aqpm=l_aqpm.item(), l_compact=l_compact.item(), l_sep=l_sep.item(),
                      r_mean=r.mean().item(), r_std=r.std().item(), margin_mean=mi.mean().item())


class PrototypeBank:
    def __init__(self, n_classes, dim, momentum=0.9, device="cpu"):
        self.rho = torch.zeros(n_classes, dim, dim, dtype=torch.complex64, device=device)
        self.seen = torch.zeros(n_classes, dtype=torch.bool)
        self.m = momentum

    def update(self, classes, R):
        for c, r in zip(classes.tolist(), R):
            self.rho[c] = r if not self.seen[c] else self.m * self.rho[c] + (1 - self.m) * r
            self.seen[c] = True


# ----------------------------------------------------------------------------- metrics
def retrieval_metrics(S, yq, yg, excl=None, ks=(1, 5, 10)):
    """S (Nq, Ng) similarity, higher = closer. excl: bool (Nq, Ng) of gallery items to drop."""
    S = S.clone().float()
    if excl is not None:
        S[excl] = -float("inf")
    order = torch.argsort(S, dim=1, descending=True)
    rel = (yg[order] == yq[:, None])
    if excl is not None:
        keep = ~torch.gather(excl, 1, order)
        rel = rel & keep
    out = {}
    for k in ks:
        out[f"R@{k}"] = rel[:, :k].any(1).float().mean().item()
    nrel = rel.sum(1).clamp_min(1)
    cum = rel.float().cumsum(1)
    ranks = torch.arange(1, rel.shape[1] + 1, device=rel.device).float()
    prec = cum / ranks
    out["mAP"] = ((prec * rel).sum(1) / nrel).mean().item()
    R = nrel
    mask = ranks[None, :] <= R[:, None]
    out["mAP@R"] = ((prec * rel * mask).sum(1) / R).mean().item()
    out["P@5"] = rel[:, :5].float().mean().item()
    # nearest-neighbour recognition
    pred1 = yg[order[:, 0]]
    top5 = yg[order[:, :5]]
    pred5 = torch.mode(top5, dim=1).values
    yq_np = yq.cpu().numpy()
    out["acc_1nn"] = (pred1 == yq).float().mean().item()
    out["macroF1_1nn"] = f1_score(yq_np, pred1.cpu().numpy(), average="macro")
    out["acc_5nn"] = (pred5 == yq).float().mean().item()
    out["macroF1_5nn"] = f1_score(yq_np, pred5.cpu().numpy(), average="macro")
    return out


def per_class_r1(S, yq, yg, excl=None):
    S = S.clone().float()
    if excl is not None:
        S[excl] = -float("inf")
    pred = yg[S.argmax(1)]
    return {int(c): (pred[yq == c] == c).float().mean().item() for c in torch.unique(yq)}


def encoding_health(v, z, state):
    F_ = VQC.fidelity(state, state)
    off = ~torch.eye(len(state), dtype=torch.bool, device=state.device)
    return dict(angle_std=(math.pi * v).std().item(), z_std_mean=z.std(0).mean().item(),
                z_mean_abs=z.abs().mean().item(), pairwise_fidelity_mean=F_[off].mean().item())
