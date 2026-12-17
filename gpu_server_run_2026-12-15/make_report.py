"""Aggregate runs/*/results.json into results/aggregated.{json,md} and REPORT.md.

Follows instructions/05_EXPERIMENT_PROTOCOL.md at the repo root: mean +- sample std over seeds,
95% CI ~ mu +- 1.96 sigma / sqrt(S), ablations as delta against the full model, gaps smaller
than the seed spread reported as ties, and the claim-discipline gate.

    python make_report.py            (run from this folder; standard library only)
"""
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

ARM_INFO = {
    "main_b0": ("B0", "ImageNet ResNet-18 + untrained 32-D head (no training)", "classical"),
    "main_triplet": ("B2", "CNN + batch-hard triplet, cosine", "classical"),
    "main_softmax": ("B6", "CNN + softmax on the 32-D embedding, kNN on embedding", "classical"),
    "main_qtriplet": ("B8", "32-D embedding -> shallow VQC, batch-hard triplet on fidelity", "quantum"),
    "main_aqpm": ("AQPM", "AQPM-QDML (reliability-weighted mixed-state prototypes, ambiguity margin)", "quantum"),
}
ABLATIONS = {  # name -> (reference, description)
    "abl_aqpm_marginbrief": ("main_aqpm", "margin m0 + g(1 - S_hard) (literal brief form, A3b)"),
    "abl_aqpm_marginfixed": ("main_aqpm", "fixed margin m0 (no ambiguity adaptation)"),
    "abl_aqpm_entangleonce": ("main_aqpm", "entangle once instead of every layer"),
    "abl_aqpm_q4": ("main_aqpm", "q = 4 qubits (default 6)"),
    "abl_aqpm_q8": ("main_aqpm", "q = 8 qubits (default 6)"),
    "abl_aqpm_L1": ("main_aqpm", "L = 1 circuit layer (default 2)"),
    "abl_aqpm_L3": ("main_aqpm", "L = 3 circuit layers (default 2)"),
    "abl_qtriplet_q8": ("main_qtriplet", "B8 with q = 8 qubits (default 6)"),
}
HEAD = ["R@1", "R@5", "R@10", "mAP", "mAP@R", "macroF1_1nn"]


def load():
    G = defaultdict(list)
    for f in sorted(glob.glob("runs/*/results.json")):
        r = json.load(open(f))
        G[os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]].append(r)
    for rs in G.values():
        rs.sort(key=lambda r: r["seed"])
    return G


def stats(v):
    mu = st.mean(v)
    sd = st.stdev(v) if len(v) > 1 else 0.0
    h = 1.96 * sd / math.sqrt(len(v))
    return {"mean": mu, "std": sd, "ci_low": mu - h, "ci_high": mu + h, "n": len(v), "values": v}


def get(r, key, split="test", proto="cross_split"):
    return r[split][proto][key]


def fmt(s, pct=True):
    k = 100 if pct else 1
    return f"{k * s['mean']:.1f} ± {k * s['std']:.1f}" if pct else f"{s['mean']:.4f} ± {s['std']:.4f}"


def md_table(header, rows, text_cols=1):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i < text_cols else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def metric_dim(r):
    return f"q={r['readout_dim']} (state 2^{r['readout_dim']}={r['embedding_dim']})" if "readout_dim" in r else str(r["embedding_dim"])


def main():
    G = load()
    meta = json.load(open("data/dataset_meta.json"))
    classes = sorted(meta["classes"], key=meta["classes"].get)
    agg = {}
    for name, rs in G.items():
        e = {"seeds": [r["seed"] for r in rs], "arm": rs[0]["arm"], "args_seed0": rs[0]["args"],
             "metric_dim": metric_dim(rs[0]), "params_classical": rs[0]["params_classical"],
             "quantum_params": rs[0].get("resources", {}).get("quantum_params", 0),
             "resources": rs[0].get("resources"),
             "best_epoch": [r["best_epoch"] for r in rs],
             "train_time_min": stats([r["train_time_s"] / 60 for r in rs])}
        for split in ("val", "test"):
            for proto in ("cross_split", "leave_one_out"):
                e[f"{split}/{proto}"] = {k: stats([get(r, k, split, proto) for r in rs])
                                         for k in rs[0][split][proto]}
        e["test/per_class_R1"] = {classes[int(c)]: stats([r["test"]["cross_split_per_class_R1"][c] for r in rs])
                                  for c in rs[0]["test"]["cross_split_per_class_R1"]}
        if "encoding_health" in rs[0]["test"]:
            e["test/encoding_health"] = {k: stats([r["test"]["encoding_health"][k] for r in rs])
                                         for k in rs[0]["test"]["encoding_health"]}
        agg[name] = e
    os.makedirs("results", exist_ok=True)
    json.dump(agg, open("results/aggregated.json", "w"), indent=1)

    T = lambda n, k, p="cross_split": agg[n][f"test/{p}"][k]
    main_arms = [n for n in ARM_INFO if n in agg]
    nseeds = {n: len(agg[n]["seeds"]) for n in agg}

    # ---------------- tables
    t1 = md_table(["class", "train", "val", "test", "all"],
                  [[c, *(meta["per_split_class"][c][s] for s in ("train", "val", "test")),
                    sum(meta["per_split_class"][c].values())] for c in classes]
                  + [["**all**", *(sum(meta["per_split_class"][c][s] for c in classes) for s in ("train", "val", "test")),
                      meta["n_crops"]]])
    # headline comparison: strongest classical *metric-learning* baseline (B1-B5), not B6 softmax or untrained B0
    metric_learning = [n for n in main_arms if ARM_INFO[n][2] == "classical" and n not in ("main_b0", "main_softmax")]
    best_cls = max(metric_learning, key=lambda n: T(n, "mAP")["mean"])
    best_q = max((n for n in main_arms if ARM_INFO[n][2] == "quantum"), key=lambda n: T(n, "mAP")["mean"])
    # bold the best classical and the best quantum value separately, per column
    best = {(fam, k): max((n for n in main_arms if ARM_INFO[n][2] == fam), key=lambda n: T(n, k)["mean"])
            for fam in ("classical", "quantum") for k in HEAD}
    rows = []
    for n in main_arms:
        cells = [f"**{fmt(T(n, k))}**" if best[(ARM_INFO[n][2], k)] == n else fmt(T(n, k)) for k in HEAD]
        rows.append([f"{ARM_INFO[n][0]} `{agg[n]['arm']}`", ARM_INFO[n][1], agg[n]["metric_dim"],
                     f"{agg[n]['params_classical'] / 1e6:.2f}M", agg[n]["quantum_params"], *cells, nseeds[n]])
    t2 = md_table(["arm", "description", "metric dim", "classical params", "quantum params",
                   "R@1", "R@5", "R@10", "mAP", "mAP@R", "macro-F1 (1-NN)", "seeds"], rows, text_cols=3)
    t2b = md_table(["arm", "R@1", "R@5", "R@10", "mAP", "mAP@R", "macro-F1 (1-NN)"],
                   [[f"{ARM_INFO[n][0]} `{agg[n]['arm']}`", *(fmt(T(n, k, "leave_one_out")) for k in HEAD)] for n in main_arms])
    t3 = md_table(["arm", "acc 1-NN", "macro-F1 1-NN", "acc 5-NN", "macro-F1 5-NN"],
                  [[f"{ARM_INFO[n][0]} `{agg[n]['arm']}`", *(fmt(T(n, k)) for k in ("acc_1nn", "macroF1_1nn", "acc_5nn", "macroF1_5nn"))]
                   for n in main_arms])
    rows = []
    for n, (ref, desc) in ABLATIONS.items():
        if n not in agg:
            continue
        cells = []
        for k in ("R@1", "mAP", "mAP@R"):
            d = [a - b for a, b in zip(T(n, k)["values"], T(ref, k)["values"])]  # paired by seed
            s = stats(d)
            spread = max(T(n, k)["std"], T(ref, k)["std"])
            tag = " (tie)" if abs(s["mean"]) < spread else ""
            cells.append(f"{100 * s['mean']:+.1f} ± {100 * s['std']:.1f}{tag}")
        rows.append([f"`{n}`", desc, f"`{ref}`", fmt(T(n, "mAP")), *cells, nseeds[n]])
    t4 = md_table(["ablation", "change", "reference", "mAP (abs)", "Δ R@1", "Δ mAP", "Δ mAP@R", "seeds"], rows, text_cols=3)
    t5 = md_table(["arm", *classes],
                  [[f"{ARM_INFO[n][0]} `{agg[n]['arm']}`", *(fmt(agg[n]["test/per_class_R1"][c]) for c in classes)] for n in main_arms])
    rows = []
    for n in sorted((m for m in agg if "test/encoding_health" in agg[m]), key=lambda m: (not m.startswith("main"), m)):
        h = agg[n]["test/encoding_health"]
        res = agg[n]["resources"]
        rows.append([f"`{n}`", res["qubits"], res["layers"], res["quantum_params"], res["two_qubit_gates"], res["depth_estimate"],
                     f"{h['pairwise_fidelity_mean']['mean']:.3f}", f"{h['z_std_mean']['mean']:.3f}", f"{h['angle_std']['mean']:.2f}",
                     f"{agg[n]['train_time_min']['mean']:.1f}"])
    t7 = md_table(["run", "q", "L", "quantum params", "2-qubit gates", "depth", "pairwise fidelity", "z std", "angle std", "train min"], rows)

    # ---------------- claim-discipline gate (05_EXPERIMENT_PROTOCOL.md)
    qa, ca = best_q, best_cls
    blocks = []
    if min(nseeds[qa], nseeds[ca]) < 3:
        blocks.append(f"Fewer than 3 seeds (quantum={nseeds[qa]}, classical={nseeds[ca]}).")
    pq, pc = agg[qa]["params_classical"] + agg[qa]["quantum_params"], agg[ca]["params_classical"]
    if abs(pq - pc) / pc > 0.10:
        blocks.append(f"Controls not parameter-matched within 10% ({pq} vs {pc}).")
    blocks.append(f"Metric dimensionality differs: {agg[qa]['metric_dim']} (quantum) vs {agg[ca]['metric_dim']}-D cosine (classical).")
    ql, ch = T(qa, "mAP")["ci_low"], T(ca, "mAP")["ci_high"]
    if not ql > ch:
        blocks.append(f"Quantum mAP lower bound ({ql:.4f}) is not above the classical upper bound ({ch:.4f}).")
    gate = {"advantage_claim_licensed": False if blocks else True, "best_quantum_arm": qa, "best_classical_arm": ca,
            "blocking_reasons": blocks}
    json.dump(gate, open("results/claim_gate.json", "w"), indent=1)

    gap = T(qa, "mAP")["mean"] - T(ca, "mAP")["mean"]
    spread = max(T(qa, "mAP")["std"], T(ca, "mAP")["std"])
    gap_txt = ("a tie (gap smaller than the seed spread)" if abs(gap) < spread else
               ("higher" if gap > 0 else "lower") + f" by {100 * abs(gap):.1f} mAP points")

    open("results/aggregated.md", "w", encoding="utf-8").write(
        "# Aggregated results (test split, cross-split retrieval, mean ± std over seeds, %)\n\n"
        + t2 + "\n\n## Ablations (Δ vs reference, paired by seed)\n\n" + t4 + "\n")

    lo, hi = min(nseeds.values()), max(nseeds.values())
    seeds_txt = str(lo) if lo == hi else f"{lo}–{hi}"
    rep = f"""# QDML for Substation Defect Recognition — GPU server run (2026-12-15)

Generated by `make_report.py` from the {sum(nseeds.values())} `runs/*/results.json` files in this folder.
All numbers are on the **test split**, **mean ± std over {seeds_txt} seeds**, in %, unless marked.
Headline protocol is **cross-split retrieval** (query = test crop, gallery = train crops); leave-one-out
(query and gallery both test, excluding the query's own near-duplicate group) is in Table 2b.
Checkpoints were selected on validation mAP; test was evaluated once with the selected checkpoint.

## 1. Claim-discipline verdict

> **Verdict:** quantum advantage claim is **{'LICENSED' if gate['advantage_claim_licensed'] else 'NOT LICENSED'}**.
>
> **Approved framing:** *resource-efficient hybrid quantum metric learning; quantum-enhanced similarity representation.*
>
> **Blocking reasons:**
{chr(10).join('> - ' + b for b in blocks)}

Best quantum arm: **{ARM_INFO[qa][0]} (`{agg[qa]['arm']}`)**, mAP {fmt(T(qa, 'mAP'))}. Strongest classical
metric-learning arm: **{ARM_INFO[ca][0]} (`{agg[ca]['arm']}`)**, mAP {fmt(T(ca, 'mAP'))}. The quantum arm is {gap_txt}.

## 2. Table 1 — Dataset and class distribution

{t1}

{meta['n_frames']} source frames, {meta['n_crops']} defect crops, {meta['distinct_source_resolutions']} distinct source resolutions.
Split {int(100 * meta['split_ratio']['train'])}/{int(100 * meta['split_ratio']['val'])}/{int(100 * meta['split_ratio']['test'])} by **near-duplicate group** (perceptual hash, Hamming ≤ {meta['ham']}):
{meta['n_groups']} groups, {meta['near_dup_pairs']} near-duplicate frame pairs, {meta['frames_in_multi_frame_groups']} frames in multi-frame groups,
so near-duplicate frames never cross splits. {100 * meta['frac_boxes_under_2pct_of_frame']:.1f}% of defect boxes cover < 2% of the frame.
Note: this run uses **6 classes** (it keeps `abnormal_meter_reading`), so it is not directly comparable to the 5-class results in `results/` at the repo root.

## 3. Table 2 — Main retrieval comparison

Bold = best classical and best quantum value in each column, marked separately. The headline
comparison is against the strongest classical *metric-learning* arm (B2), not softmax (B6) or the untrained B0.

{t2}

### Table 2b — Leave-one-out retrieval (within test, near-duplicate group excluded)

{t2b}

## 4. Table 3 — Nearest-neighbour recognition

{t3}

Few-shot episodes were not run in this study.

## 5. Table 4 — Ablations (Δ against the reference model, paired by seed)

{t4}

"(tie)" = the gap is smaller than the seed spread of either arm, so it is reported as a tie.

## 6. Table 5 — Per-class R@1 (test, cross-split)

{t5}

## 7. Quantum resources and encoding health

{t7}

Pairwise fidelity = mean fidelity between different test states (lower = states more spread out; not by itself better).
z std = mean per-qubit std of the Pauli-Z read-out; angle std = std of the encoding angles (radians).
`two_qubit_gates`/`depth` are for one encoder pass; the simulator wall clock understates hardware cost.

## 8. Not covered by this run

Robustness (Table 6), open-set (Table 8), few-shot, the CQHN grid and figures were not run here.
Model checkpoints (`best.pt`, ~45 MB each) and the image data are kept on the GPU server, not in git.
"""
    open("REPORT.md", "w", encoding="utf-8").write(rep)
    print(f"{len(agg)} arms, {sum(nseeds.values())} runs -> REPORT.md, results/aggregated.{{json,md}}, results/claim_gate.json")
    print(f"best quantum {qa} mAP {fmt(T(qa, 'mAP'))} | best classical {ca} mAP {fmt(T(ca, 'mAP'))}")


if __name__ == "__main__":
    main()
