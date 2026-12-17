# Aggregated results (test split, cross-split retrieval, mean ± std over seeds, %)

| arm | description | metric dim | classical params | quantum params | R@1 | R@5 | R@10 | mAP | mAP@R | macro-F1 (1-NN) | seeds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 `b0` | ImageNet ResNet-18 + untrained 32-D head (no training) | 32 | 11.19M | 0 | 81.6 ± 1.2 | **93.1 ± 0.8** | **96.1 ± 0.2** | 46.5 ± 1.6 | 30.0 ± 1.6 | 76.9 ± 1.2 | 3 |
| B2 `triplet` | CNN + batch-hard triplet, cosine | 32 | 11.19M | 0 | **90.5 ± 0.9** | 93.1 ± 0.4 | 93.7 ± 0.4 | 92.5 ± 1.0 | 89.9 ± 1.3 | **87.1 ± 0.8** | 3 |
| B6 `softmax` | CNN + softmax on the 32-D embedding, kNN on embedding | 32 | 11.19M | 0 | 89.9 ± 0.9 | 91.7 ± 1.2 | 92.1 ± 1.1 | **92.6 ± 0.7** | **90.0 ± 1.1** | 85.4 ± 1.5 | 3 |
| B8 `qtriplet` | 32-D embedding -> shallow VQC, batch-hard triplet on fidelity | q=6 (state 2^6=64) | 11.19M | 24 | 65.9 ± 6.1 | 84.6 ± 2.1 | 89.6 ± 1.7 | 39.6 ± 4.7 | 25.1 ± 5.5 | 59.1 ± 8.5 | 3 |
| AQPM `aqpm` | AQPM-QDML (reliability-weighted mixed-state prototypes, ambiguity margin) | q=6 (state 2^6=64) | 11.19M | 24 | **90.2 ± 0.6** | **92.7 ± 1.1** | **93.3 ± 0.6** | **92.0 ± 1.1** | **89.4 ± 1.5** | **86.0 ± 0.9** | 3 |

## Ablations (Δ vs reference, paired by seed)

| ablation | change | reference | mAP (abs) | Δ R@1 | Δ mAP | Δ mAP@R | seeds |
|---|---|---|---:|---:|---:|---:|---:|
| `abl_aqpm_marginbrief` | margin m0 + g(1 - S_hard) (literal brief form, A3b) | `main_aqpm` | 92.4 ± 0.1 | -0.2 ± 0.6 (tie) | +0.4 ± 1.0 (tie) | +0.4 ± 1.3 (tie) | 3 |
| `abl_aqpm_marginfixed` | fixed margin m0 (no ambiguity adaptation) | `main_aqpm` | 91.8 ± 1.2 | -0.6 ± 2.3 (tie) | -0.2 ± 2.1 (tie) | -0.5 ± 3.0 (tie) | 3 |
| `abl_aqpm_entangleonce` | entangle once instead of every layer | `main_aqpm` | 91.4 ± 1.0 | -1.5 ± 2.1 (tie) | -0.6 ± 1.6 (tie) | -1.2 ± 2.3 (tie) | 3 |
| `abl_aqpm_q4` | q = 4 qubits (default 6) | `main_aqpm` | 91.8 ± 0.2 | -0.3 ± 0.4 (tie) | -0.2 ± 0.9 (tie) | -0.3 ± 1.6 (tie) | 3 |
| `abl_aqpm_q8` | q = 8 qubits (default 6) | `main_aqpm` | 92.0 ± 0.6 | -0.4 ± 1.8 (tie) | -0.0 ± 1.4 (tie) | -0.3 ± 2.2 (tie) | 3 |
| `abl_aqpm_L1` | L = 1 circuit layer (default 2) | `main_aqpm` | 91.2 ± 1.0 | -1.1 ± 1.5 | -0.8 ± 2.1 (tie) | -0.9 ± 2.9 (tie) | 3 |
| `abl_aqpm_L3` | L = 3 circuit layers (default 2) | `main_aqpm` | 91.5 ± 1.0 | -0.9 ± 0.6 | -0.5 ± 1.7 (tie) | -0.7 ± 1.9 (tie) | 3 |
| `abl_qtriplet_q8` | B8 with q = 8 qubits (default 6) | `main_qtriplet` | 36.4 ± 3.2 | -3.2 ± 4.5 (tie) | -3.2 ± 6.8 (tie) | -3.5 ± 7.9 (tie) | 3 |
