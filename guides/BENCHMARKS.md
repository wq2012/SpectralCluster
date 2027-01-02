# Benchmarks & Performance Report (`v1.0.0`)

All benchmarks below were measured on a single CPU thread (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) using real speaker embeddings extracted by [FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker) (`flaxspeaker` ONNX) on **AMI Meeting Corpus** (16 full test meetings, ~9.1 h, close-talk IHM & far-field SDM Array1-01) and **VoxConverse Dev** (60 sessions, 1–17 speakers), plus 8 standard non-audio clustering datasets.

---

## 1. Real-Audio Offline Speaker Diarization (Sliding Window)

| Corpus | Method | DER (%) ↓ | $K$-MAE ↓ | Exact $K$ ↑ | Med (ms) ↓ | Total (s) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AMI IHM** *(16 full meetings, close-talk)* | **`SC preset("diarization")` [Auto-$K$]** | **2.11** | **0.12** | **93.8%** | **65.5** | **1.09** |
| | `SC preset("diarization")` [Oracle-$K$] | 2.53 | 0.00 | 100.0% | 60.9 | 0.93 |
| | `sklearn Spectral` (`nn=15`, QR, Oracle-$K$) | 3.16 | 0.00 | 100.0% | 177.9 | 3.16 |
| | `SC Turn-to-Diarize 2022` (AutoTune) | 6.24 | 0.50 | 62.5% | 2599.1 | 42.75 |
| | `sklearn AHC` (cosine, `thr=0.60`, Auto-$K$) | 8.88 | 17.25 | 0.0% | 297.9 | 4.72 |
| | `SC ICASSP 2018` (fixed `p=0.95`) | 13.58 | 1.12 | 31.2% | 504.0 | 8.37 |
| | `sklearn HDBSCAN` (cosine, Auto-$K$) | 17.10 | 1.19 | 18.8% | 81.4 | 1.27 |
| **AMI SDM** *(16 full meetings, far-field)* | **`SC SelfTuning-cos` [Oracle-$K$]** | **4.70** | **0.00** | **100.0%** | **81.9** | **1.27** |
| | `sklearn Spectral` (`nn=15`, QR, Oracle-$K$) | 5.52 | 0.00 | 100.0% | 241.3 | 4.28 |
| | `SC preset("diarization")` [Oracle-$K$] | 6.68 | 0.00 | 100.0% | 61.3 | 0.94 |
| | **`SC SelfTuning-cos` [Auto-$K$]** | **8.20** | **0.69** | **56.2%** | **86.8** | **1.34** |
| | `SC preset("diarization")` [Auto-$K$] | 12.16 | 1.06 | 31.2% | 69.4 | 1.10 |
| | `SC Turn-to-Diarize 2022` (AutoTune) | 15.78 | 0.88 | 37.5% | 2717.2 | 41.97 |
| | `sklearn AHC` (cosine, `thr=0.60`, Auto-$K$) | 23.49 | 66.50 | 0.0% | 306.1 | 4.81 |
| | `SC ICASSP 2018` (fixed `p=0.95`) | 23.69 | 1.38 | 25.0% | 530.6 | 8.72 |
| | `sklearn HDBSCAN` (cosine, Auto-$K$) | 32.72 | 1.94 | 0.0% | 79.8 | 1.28 |
| **VoxConverse** *(60 sessions, 1–17 speakers)* | **`SC preset("diarization")` [Auto-$K$]** | **1.15** | **0.33** | **73.3%** | **13.9** | **0.92** |
| | `sklearn AHC` (cosine, `thr=0.60`, Auto-$K$) | 1.98 | 2.93 | 21.7% | 7.8 | 1.17 |
| | `SC preset("diarization")` [Oracle-$K$] | 2.41 | 0.00 | 100.0% | 6.8 | 0.53 |
| | `sklearn HDBSCAN` (cosine, Auto-$K$) | 4.03 | 0.70 | 53.3% | 5.2 | 0.50 |
| | `SC Turn-to-Diarize 2022` (AutoTune) | 7.35 | 1.58 | 36.7% | 113.6 | 10.18 |
| | `sklearn Spectral` (`nn=15`, QR, Oracle-$K$) | 9.09 | 0.00 | 100.0% | 9.1 | 0.92 |
| | `SC ICASSP 2018` (fixed `p=0.95`) | 20.66 | 2.45 | 25.0% | 11.9 | 1.46 |

**Key takeaways:**
- On **AMI IHM**, Auto-$K$ `preset("diarization")` (`2.11% DER`, `1.09s`) beats **Oracle-$K$ `sklearn Spectral`** (`3.16% DER`, `3.16s`) while running **2.9× faster** and **39× faster** than legacy `Turn-to-Diarize` (`6.24% DER`, `42.75s`).
- On reverberant far-field **AMI SDM**, local cosine scaling (`SelfTuning(metric="cosine")`) wins both Auto-$K$ (`8.20% DER` vs. `15.78%`–`32.72%` for all other Auto-$K$ methods) and Oracle-$K$ (`4.70% DER` vs. `5.52%` `sklearn Spectral`, **3.4× faster**).
- On **VoxConverse (1–17 speakers)**, Auto-$K$ `preset("diarization")` achieves **`1.15% DER`** (`73.3%` exact $K$) vs. `4.03%` HDBSCAN and `9.09%` Oracle-$K$ `sklearn Spectral`.

---

## 2. Turn-Level & Constrained Diarization (Soft vs. Hard)

| Corpus | Method | DER (%) ↓ | Conf (%) ↓ | $K$-MAE ↓ | ML Sat ↑ | CL Sat ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AMI IHM Turns** *(16 meetings)* | **`SC diarization_hard_constrained` (100% oracle)** | **2.25** | 1.40 | **0.25** | **100.0%** | **100.0%** |
| | **`SC diarization_hard_constrained` (50% oracle)** | **3.32** | 1.26 | 0.25 | **100.0%** | **100.0%** |
| | **`SC diarization_constrained` (soft, oracle)** | **3.66** | **1.25** | 0.25 | 84.4% | 79.5% |
| | `SC diarization_constrained` (soft, 5% noise) | 3.69 | 1.26 | 0.25 | 83.1% | 73.2% |
| | `sklearn HDBSCAN` (cosine, Auto-$K$) | 4.27 | 1.28 | 0.25 | — | — |
| | `SC diarization` + duration weight (unconstrained) | 4.33 | 1.36 | 0.25 | — | — |
| | `sklearn Spectral` (`nn=15`, QR, Oracle-$K$) | 6.45 | 3.41 | 0.00 | — | — |
| | `SC Legacy turntodiarize` (oracle turns) | 6.88 | 3.97 | 0.38 | 78.1% | 76.8% |
| **VoxConverse Turns** *(60 sessions)* | **`SC diarization_constrained` (soft, oracle)** | **1.89** | 1.24 | **0.68** | 97.7% | 87.2% |
| | **`SC diarization_hard_constrained` (100% oracle)** | **2.11** | **1.17** | 0.72 | **100.0%** | **100.0%** |
| | `SC diarization` + duration weight (unconstrained) | 2.12 | 1.38 | 0.72 | — | — |
| | `SC diarization_constrained` (soft, 5% noise) | 2.20 | 1.53 | 0.80 | 96.1% | 63.8% |
| | `SC diarization_hard_constrained` (50% oracle) | 2.23 | 1.35 | 0.75 | **100.0%** | **100.0%** |
| | `sklearn HDBSCAN` (cosine, Auto-$K$) | 5.97 | 5.39 | 1.80 | — | — |
| | `SC Legacy turntodiarize` (oracle turns) | 10.39 | 9.69 | 1.83 | 93.8% | 76.2% |
| | `sklearn Spectral` (`nn=15`, QR, Oracle-$K$) | 18.53 | 17.49 | 0.00 | — | — |

### Adversarial Constraint Satisfaction ($N=60$, 3 Well-Separated Orthogonal Clusters)

| Method | Strong ML (Cross-Cluster) | Strong CL (Same-Cluster) | Transitive ML (3-Cluster Chain) | 3-CL Clique (Same-Cluster) |
| :--- | :---: | :---: | :---: | :---: |
| `AffinityIntegration` (Smooth, soft) | Fail | Fail | Fail | Fail |
| `ConstraintPropagation` (E2CP, soft) | Fail | Fail | Fail | Fail |
| `NormalizedConstraintPropagation` (soft) | Fail | Fail | Fail | Fail |
| `Legacy Turn-to-Diarize` (CP + AutoTune) | Fail | Fail | Fail | Fail |
| **`v1.0 HardConstrained` (ML + CL enforced)** | **Pass** | **Pass** | **Pass** | **Pass** |
| **`v1.0 TurnToDiarize + enforce_hard_constraints=True`** | **Pass** | **Pass** | **Pass** | **Pass** |

---

## 3. Streaming Multi-Stage Clustering vs. Unbounded Offline

| Corpus | Mode (`U1=200, U2=400`, Hungarian Deflicker) | DER (%) ↓ | $K$-MAE ↓ | Exact $K$ ↑ | Step Med (ms) | Step P95 (ms) | Flicker (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMI IHM** *(16 full meetings)* | Unbounded Offline (`preset("diarization")`) | 2.11 | 0.12 | 93.8% | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 13.49 | 1.06 | 31.2% | 15.03 | 19.93 | 1.54% |
| | **Streaming: `v1.0 WeightedWard` (`from_preset`)** | **2.63** | **0.25** | **81.2%** | 20.54 | 50.45 | **1.03%** |
| **VoxConverse** *(60 sessions)* | Unbounded Offline (`preset("diarization")`) | 1.15 | 0.33 | 73.3% | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 1.80 | 0.75 | 63.3% | 6.37 | 19.29 | 0.12% |
| | **Streaming: `v1.0 WeightedWard` (`from_preset`)** | **1.40** | **0.62** | **66.7%** | 6.77 | 20.10 | 0.14% |

See [STREAMING.md](STREAMING.md) for the root-cause analysis of long-stream mega-centroid collapse and how `WeightedWard` fixes it.

---

## 4. General-Purpose Auto-$K$ Clustering (8 Non-Audio Benchmarks)

Evaluated across `Digits` ($N=1797, K=10$), `Wine` ($N=178, K=3$), `BreastCancer` ($N=569, K=2$), `Iris` ($N=150, K=3$), `TwoMoons` ($N=600, K=2$), `Circles` ($N=600, K=2$), `MultiScale5` ($N=800, K=5$), and `Hypersphere6` ($N=1000, K=6$):

| Method | Auto-$K$? | Mean ARI ↑ | Mean NMI ↑ | $K$-MAE ↓ | Total Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SC preset("general")` (SelfTuning + AlignmentCost + QR)** | **Yes** | **0.8512** | **0.8662** | **0.12** | 178.8 |
| `sklearn Spectral` (`nn=10`, QR, Oracle-$K$) | No | 0.8159 | 0.8128 | 0.00 | 136.5 |
| `sklearn AHC` (Ward, Oracle-$K$) | No | 0.6576 | 0.6632 | 0.00 | 134.6 |
| `sklearn HDBSCAN` (`min_cluster_size=10`) | Yes | 0.6013 | 0.6330 | 1.50 | 476.7 |
| `SC Legacy default` (Auto-$K$) | Yes | 0.3690 | 0.4274 | 3.88 | 212.3 |

`preset("general")` estimates exact $K$ on **7 out of 8** datasets (`K-MAE = 0.12`) and achieves higher Mean ARI (`0.8512`) and Mean NMI (`0.8662`) than **Oracle-$K$ `sklearn Spectral`** (`0.8159` / `0.8128`).

---

## 5. Runtime Scaling: `v0.2.24` vs. `v1.0.0` (Single CPU Thread, ms)

| $N$ | `v1.0 diarization` (Auto-$K$) | `sklearn Spectral` (Oracle-$K$) | `v1.0 icassp2018` | `v0.2.24 icassp2018` | `v1.0 turntodiarize` | `v0.2.24 turntodiarize` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | **4.0** | 4.2 | 4.4 | 18.9 *(4.3× slower)* | 16.6 | 18.8 *(1.1× slower)* |
| 300 | **9.4** | 6.8 | 9.5 | 33.4 *(3.5× slower)* | 74.0 | 147.0 *(2.0× slower)* |
| 600 | **13.9** | 13.6 | 22.3 | 185.8 *(8.3× slower)* | 195.2 | 690.6 *(3.5× slower)* |
| 1,000 | **23.1** | 28.0 | 73.2 | 657.7 *(9.0× slower)* | 641.4 | 2,471.7 *(3.9× slower)* |
| 2,000 | **56.0** | 109.6 | 387.3 | 4,379.6 *(11.3× slower)* | 2,591.9 | — |
| 3,500 | **132.2** | 386.4 | 1,864.2 | — | — | — |

At $N=2{,}000$, `v1.0 icassp2018` is **11.3× faster** than `v0.2.24` with identical mathematical output (residual $< 10^{-12}$), and sparse `v1.0 diarization` (`56.0 ms` at $N=2{,}000$; `132.2 ms` at $N=3{,}500$) is **2.0×–2.9× faster** than Oracle-$K$ `sklearn Spectral` while also estimating $K$ automatically.
