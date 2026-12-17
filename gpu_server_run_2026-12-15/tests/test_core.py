import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from qdml.core import aqpm_loss, batch_hard_triplet, retrieval_metrics  # noqa: E402
from qdml.quantum import VQC  # noqa: E402

torch.manual_seed(0)
# retrieval metrics vs sklearn
S = torch.rand(40, 60)
yq, yg = torch.randint(0, 3, (40,)), torch.randint(0, 3, (60,))
m = retrieval_metrics(S, yq, yg)
ap = np.mean([average_precision_score((yg == yq[i]).numpy(), S[i].numpy()) for i in range(40)])
r1 = (yg[S.argmax(1)] == yq).float().mean().item()
print("mAP", m["mAP"], "sklearn", ap, "| R@1", m["R@1"], r1)
assert abs(m["mAP"] - ap) < 1e-6 and abs(m["R@1"] - r1) < 1e-9
# exclusion: excluded relevant items must not count
excl = torch.zeros(40, 60, dtype=torch.bool)
excl[:, :30] = True
m2 = retrieval_metrics(S, yq, yg, excl=excl)
ap2 = np.mean([average_precision_score((yg[30:] == yq[i]).numpy(), S[i, 30:].numpy()) for i in range(40)
               if (yg[30:] == yq[i]).any()])
print("mAP excl", m2["mAP"], "sklearn", ap2)
assert abs(m2["mAP"] - ap2) < 1e-6

# batch-hard triplet never uses a same-class negative; all-one-class rows excluded
y = torch.tensor([0, 0, 0, 1])
D = torch.rand(4, 4)
l, info = batch_hard_triplet(D, y, 0.2)
assert info["valid_frac"] == 0.75  # row 3 has no positive
l, info = batch_hard_triplet(D, torch.zeros(4, dtype=torch.long), 0.2)
assert info["valid_frac"] == 0 and l.item() == 0

# AQPM: gradients reach states and reliability; normalised r cannot zero the loss by scaling
vqc = VQC(4, 2)
v = (torch.rand(12, 4) * 2 - 1).requires_grad_()
rr = torch.full((12,), 0.5, requires_grad=True)
yb = torch.arange(3).repeat_interleave(4)
cfg = dict(margin_form="ambiguity", m0=0.1, gamma=0.2, lambda_p=0.5, lambda_sep=1.0, m_p=0.5, lambda_r=0.0, r_star=0.5)
loss, info = aqpm_loss(vqc(v), yb, rr, cfg)
loss.backward()
assert torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0
l1, _ = aqpm_loss(vqc(v), yb, torch.full((12,), 0.5), cfg)
l2, _ = aqpm_loss(vqc(v), yb, torch.full((12,), 0.01), cfg)
print("aqpm loss r=.5", l1.item(), "r=.01", l2.item(), info)
assert abs(l1.item() - l2.item()) < 1e-5  # F3: uniform rescaling of r changes nothing
print("ok")
