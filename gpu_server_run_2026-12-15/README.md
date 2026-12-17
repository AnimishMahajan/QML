# QDML substation study — GPU server run (2026-12-15)

A self-contained re-run of the QDML study on the GPU cluster (2× NVIDIA A30), with **3 seeds per arm**,
so the headline tables meet the ≥3-seed rule in [`instructions/05_EXPERIMENT_PROTOCOL.md`](../instructions/05_EXPERIMENT_PROTOCOL.md).

**Results: [REPORT.md](REPORT.md)** · machine-readable: [`results/aggregated.json`](results/aggregated.json),
[`results/claim_gate.json`](results/claim_gate.json)

This folder has its own compact implementation (`qdml/`), separate from `src/qdml` at the repo root, and its
own data split (6 classes, near-duplicate-group split), so its numbers are not directly comparable with
`results/` at the repo root.

## Headline (test, cross-split retrieval, mean ± std over 3 seeds)

| arm | R@1 | mAP | mAP@R |
|---|---:|---:|---:|
| B2 triplet (classical) | 90.5 ± 0.9 | 92.5 ± 1.0 | 89.9 ± 1.3 |
| B6 softmax (classical) | 89.9 ± 0.9 | 92.6 ± 0.7 | 90.0 ± 1.1 |
| **AQPM-QDML (quantum, q=6, L=2, 24 circuit params)** | 90.2 ± 0.6 | 92.0 ± 1.1 | 89.4 ± 1.5 |
| B8 VQC triplet (quantum) | 65.9 ± 6.1 | 39.6 ± 4.7 | 25.1 ± 5.5 |

AQPM ties the strongest classical metric-learning baseline (gap within the seed spread) while reading out
6 qubits instead of a 32-D embedding, and is far ahead of the plain VQC-triplet arm. The quantum advantage
claim is **not licensed** (metric dimensionality differs; intervals overlap). See REPORT.md for all tables.

## Layout

```
qdml/                package: prepare.py (VOC zip -> crops + split), core.py (data, model, losses,
                     metrics), quantum.py (statevector VQC), train.py (one arm, one seed)
tests/               test_core.py, test_quantum.py
data/                dataset_meta.json (split audit), manifest.csv (every crop, its split and group)
runs/<arm>_s<seed>/  results.json (val + test metrics, resources), log.jsonl (per-epoch training log)
results/             aggregated.{json,md}, claim_gate.json  (written by make_report.py)
logs/                training, queue and smoke-test logs
jobs.txt             the 39 runs (name | train.py arguments)
make_report.py       rebuilds results/ and REPORT.md from runs/*/results.json (stdlib only)
*.sh, leak.py, rep*.py   helper scripts used on the server (prep, smoke test, job queue, status, leakage check)
```

Not in git: the raw dataset zip and image crops (`raw/`, `data/crops/`), and the model checkpoints
(`runs/*/best.pt`, ~45 MB each), which stay on the GPU server.

## Reproduce

The shell scripts `cd ~/qdml`, so copy this folder to `~/qdml` first (or edit that line).

```bash
python -m venv .venv && .venv/bin/pip install torch torchvision pandas scikit-learn pillow
# put the dataset zip at raw/substation.zip, then:
bash prep.sh                       # -> data/crops, data/manifest.csv, data/dataset_meta.json
bash smoke.sh                      # 2-epoch smoke test of every arm
bash start_queue.sh                # runs every line of jobs.txt, 2 workers per GPU
python make_report.py              # -> results/, REPORT.md
```

One run by hand: `python -m qdml.train --arm aqpm --seed 0 --data data --out runs/main_aqpm_s0`
(arms: `b0`, `triplet`, `softmax`, `qtriplet`, `aqpm`; see `jobs.txt` for the ablation flags).
