"""Train one arm, checkpoint on validation mAP, then evaluate once on test.

arms:
  b0        pretrained ResNet-18 + untrained 32-D head, cosine (no training)
  triplet   B2  CNN + batch-hard triplet (cosine distance)
  softmax   B6  CNN + softmax classifier on the 32-D embedding, kNN on the embedding
  qtriplet  B8  classical embedding + shallow VQC, batch-hard triplet on fidelity distance
  aqpm      B9  AQPM-QDML
Retrieval protocols: cross_split (query = val/test, gallery = train) is the headline;
leave_one_out inside the split, excluding the query itself and its near-duplicate group.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .core import (Crops, Net, PKSampler, PrototypeBank, aqpm_loss, batch_hard_triplet,
                   encoding_health, eval_tf, per_class_r1, retrieval_metrics, similarity, train_tf)

QUANTUM_ARMS = {"qtriplet", "aqpm"}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def embed(model, loader, dev, quantum):
    model.eval()
    E, Y, V, Z = [], [], [], []
    for x, y, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x.to(dev, non_blocking=True))
        E.append(o["state"] if quantum else o["x"].float())
        Y.append(y)
        if quantum:
            V.append(o["v"])
            Z.append(o["z"])
    out = dict(E=torch.cat(E), y=torch.cat(Y).to(dev))
    if quantum:
        out.update(v=torch.cat(V), z=torch.cat(Z))
    return out


def evaluate(model, loaders, dfs, dev, quantum, split):
    g = embed(model, loaders["train_eval"], dev, quantum)
    q = embed(model, loaders[split], dev, quantum)
    S = similarity(q["E"], g["E"], quantum)
    res = {"cross_split": retrieval_metrics(S, q["y"], g["y"]),
           "cross_split_per_class_R1": per_class_r1(S, q["y"], g["y"])}
    grp = torch.tensor(pd.factorize(dfs[split].group)[0], device=dev)
    excl = grp[:, None] == grp[None, :]  # self + same near-duplicate group
    Sl = similarity(q["E"], q["E"], quantum)
    res["leave_one_out"] = retrieval_metrics(Sl, q["y"], q["y"], excl=excl)
    if quantum:
        res["encoding_health"] = encoding_health(q["v"], q["z"], q["E"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["b0", "triplet", "softmax", "qtriplet", "aqpm"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--q", type=int, default=6)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--no-entangle-every", action="store_true")
    ap.add_argument("--P", type=int, default=6)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-quantum", type=float, default=3e-2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--margin-form", default="ambiguity", choices=["ambiguity", "brief", "fixed"])
    ap.add_argument("--m0", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--lambda-p", type=float, default=0.5)
    ap.add_argument("--lambda-sep", type=float, default=1.0)
    ap.add_argument("--m-p", type=float, default=0.5)
    ap.add_argument("--lambda-r", type=float, default=0.01)
    ap.add_argument("--r-star", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="2 epochs, 20 steps each")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "DONE")):
        print("already done:", a.out)
        return
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    dev = "cuda"
    quantum = a.arm in QUANTUM_ARMS
    man = pd.read_csv(os.path.join(a.data, "manifest.csv"))
    dfs = {s: man[man.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    n_classes = int(man.label.max()) + 1
    train_ds = Crops(a.data, dfs["train"], train_tf())
    mk = lambda df: DataLoader(Crops(a.data, df, eval_tf()), batch_size=128, shuffle=False,
                               num_workers=a.workers, pin_memory=True)
    loaders = {"train_eval": mk(dfs["train"]), "val": mk(dfs["val"]), "test": mk(dfs["test"])}
    steps = len(train_ds) // (a.P * a.K)
    if a.smoke:
        a.epochs, steps = 2, 20
    sampler = PKSampler(train_ds.labels, a.P, a.K, steps, a.seed)
    tl = DataLoader(train_ds, batch_sampler=sampler, num_workers=a.workers, pin_memory=True,
                    persistent_workers=True)

    model = Net(d=a.d, quantum=quantum, q=a.q, L=a.L, n_classes=n_classes,
                every=not a.no_entangle_every).to(dev)
    cfg = dict(margin_form=a.margin_form, m0=a.m0, gamma=a.gamma, lambda_p=a.lambda_p,
               lambda_sep=a.lambda_sep, m_p=a.m_p, lambda_r=a.lambda_r, r_star=a.r_star)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time()
    best, best_ep = -1.0, -1
    if a.arm != "b0":
        qp = [p for n, p in model.named_parameters() if n.startswith("vqc.")]
        cp = [p for n, p in model.named_parameters() if not n.startswith("vqc.")]
        groups = [{"params": cp, "lr": a.lr, "weight_decay": a.wd}]
        if qp:
            groups.append({"params": qp, "lr": a.lr_quantum, "weight_decay": 0.0})  # F9
        opt = torch.optim.AdamW(groups)
        total = a.epochs * steps
        wu = a.warmup * steps
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, total - wu))))
        bank = PrototypeBank(n_classes, 2 ** a.q, device=dev) if a.arm == "aqpm" else None
        for ep in range(a.epochs):
            model.train()
            agg = {}
            for x, y, _ in tl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(x)
                if a.arm == "triplet":
                    D = 1 - o["x"].float() @ o["x"].float().T
                    loss, info = batch_hard_triplet(D, y, a.margin)
                elif a.arm == "softmax":
                    loss = F.cross_entropy(model.cls(o["x"].float()), y)
                    info = {}
                elif a.arm == "qtriplet":
                    D = 1 - similarity(o["state"], o["state"], True)
                    loss, info = batch_hard_triplet(D, y, a.margin)
                else:
                    loss, info = aqpm_loss(o["state"], y, o["r"], cfg, bank)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                info["loss"] = loss.item()
                for k, v in info.items():
                    agg.setdefault(k, []).append(v)
            val = evaluate(model, loaders, dfs, dev, quantum, "val")
            m = val["cross_split"]["mAP"]
            rec = {"epoch": ep, "time_s": round(time.time() - t0, 1),
                   **{k: float(np.mean(v)) for k, v in agg.items()},
                   "val_mAP": m, "val_R1": val["cross_split"]["R@1"],
                   "val_mAPR": val["cross_split"]["mAP@R"]}
            if quantum:
                rec.update({"enc_" + k: v for k, v in val["encoding_health"].items()})
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if m > best:
                best, best_ep = m, ep
                torch.save({"state": model.state_dict(), "args": vars(a), "epoch": ep},
                           os.path.join(a.out, "best.pt"))
        model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=dev)["state"])
    res = {"arm": a.arm, "seed": a.seed, "args": vars(a), "best_epoch": best_ep, "best_val_mAP": best,
           "train_time_s": round(time.time() - t0, 1),
           "val": evaluate(model, loaders, dfs, dev, quantum, "val"),
           "test": evaluate(model, loaders, dfs, dev, quantum, "test"),
           "params_classical": sum(p.numel() for n, p in model.named_parameters() if not n.startswith("vqc.")),
           "embedding_dim": (2 ** a.q if quantum else a.d)}
    if quantum:
        res["resources"] = model.vqc.resources()
        res["readout_dim"] = a.q
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    t = res["test"]["cross_split"]
    print(f"TEST {a.arm} s{a.seed}: R@1 {t['R@1']:.4f} mAP {t['mAP']:.4f} mAP@R {t['mAP@R']:.4f} "
          f"macroF1(1nn) {t['macroF1_1nn']:.4f}")
    if not a.smoke:
        open(os.path.join(a.out, "DONE"), "w").write(time.ctime())


if __name__ == "__main__":
    main()
