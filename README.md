# SpectralCluster

[![Python application](https://github.com/wq2012/SpectralCluster/workflows/Python%20application/badge.svg)](https://github.com/wq2012/SpectralCluster/actions)
[![PyPI Version](https://img.shields.io/pypi/v/spectralcluster.svg)](https://pypi.org/project/spectralcluster/)
[![Python Versions](https://img.shields.io/pypi/pyversions/spectralcluster.svg)](https://pypi.org/project/spectralcluster/)
[![Downloads](https://static.pepy.tech/badge/spectralcluster)](https://www.pepy.tech/projects/spectralcluster)
[![codecov](https://codecov.io/gh/wq2012/SpectralCluster/branch/master/graph/badge.svg)](https://codecov.io/gh/wq2012/SpectralCluster)
[![API Documentation](https://img.shields.io/badge/api-documentation-blue.svg)](https://wq2012.github.io/SpectralCluster)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wq2012/SpectralCluster/blob/master/notebooks/spectralcluster_quickstart.ipynb)

Fast, pure-NumPy/SciPy **Auto-K**, **Constrained (Soft & Hard)**, and **Real-Time Streaming** Spectral Clustering in Python — engineered first for **Speaker Diarization** and generalized for **arbitrary tabular, manifold, and embedding clustering**.

- **100% Backwards-Compatible (`v1.1.0`)**: Bare `SpectralClusterer()`, `MultiStageClusterer(...)`, and exact paper configs (`icassp2018`, `turntodiarize`, `nme2019`, `multistage2022`) work identically to `v0.2.x` while running **4×–11× faster**.
- **Wins Head-to-Head Across Close-Talk, Far-Field, Streaming & Large Scale**: Auto-K `preset("diarization")` (`2.11% DER` AMI IHM, `1.15% DER` VoxConverse) and Auto-K `preset("diarization_farfield")` with pure-NumPy **VBx HMM** (`4.62% DER` AMI SDM) both beat **Oracle-K `scikit-learn` `SpectralClustering`**, while `preset("diarization_large")` scales to **N=50,000 in 316 ms** on 1 CPU thread.
- **Diarization Power Features, Zero Heavy Dependencies**: Only `numpy`, `scipy`, and `scikit-learn`. Includes pure-NumPy **VBx**, **enrolled anchor speakers** (`predict_with_enrollment`), **overlap-aware soft probabilities** (`predict_proba` / `predict_top_k`), pluggable ANN `neighbors_fn` (`faiss`/`hnswlib`), ultra-low-latency strided streaming (`recluster_every`), and full `scikit-learn` estimator compatibility.

![refinement](https://raw.githubusercontent.com/wq2012/SpectralCluster/master/resources/refinement.png)

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Offline Speaker Diarization](#1-offline-speaker-diarization)
  - [2. Constrained Clustering](#2-constrained-clustering)
  - [3. Real-Time Streaming Speaker Diarization](#3-real-time-streaming-speaker-diarization)
  - [4. General-Purpose Auto-K Clustering](#4-general-purpose-auto-k-clustering)
  - [5. Exact Paper Reproductions](#5-exact-paper-reproductions)
- [Headline Benchmarks](#headline-benchmarks)
- [Documentation and Guides](#documentation-and-guides)
- [Release History](#release-history)
- [Video Walkthroughs](#video-walkthroughs)
- [Related Open-Source Ecosystem](#related-open-source-ecosystem)
- [Citations](#citations)
- [Star History](#star-history)

---

## Installation

```bash
pip install spectralcluster
```

---

## Quick Start

Try every `v1.1.0` feature interactively in your browser (runs in ~15 s on free CPU): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wq2012/SpectralCluster/blob/master/notebooks/spectralcluster_quickstart.ipynb)

### 1. Offline Speaker Diarization

```python
from spectralcluster import SpectralClusterer

# Close-talk & broadcast (Auto-K, 1-15 speakers)
clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(embeddings)  # shape: (n_samples, n_features)

# Far-field / reverberant audio (local-scale SelfTuning + pure-NumPy VBx HMM)
ff = SpectralClusterer.from_preset("diarization_farfield")
labels_ff = ff.predict(embeddings)
top_labels, top_probs = ff.predict_top_k(embeddings, top_k=2, min_prob=0.25)

# Semi-supervised enrolled anchor speakers + automatic unknown discovery
labels_enr, names = clusterer.predict_with_enrollment(
    embeddings, {"Alice": alice_utts, "Bob": bob_vec}, enrollment_threshold=0.50)

# Multi-hour / large-scale corpora (O(N * m) Sparse LSC when N >= 2,500)
labels_big = SpectralClusterer.from_preset("diarization_large").predict(embs_50k)
```

*For duration-weighted turns (`sample_weight`), standalone `vbx_refine`, or pluggable ANN `neighbors_fn` (`faiss`/`hnswlib`), see [guides/DIARIZATION.md](https://github.com/wq2012/SpectralCluster/blob/master/guides/DIARIZATION.md).*

### 2. Constrained Clustering

```python
from spectralcluster import ConstraintMatrix, SpectralClusterer

# Build pairwise Must-Link (+1) / Cannot-Link (-1) matrix from turn scores or custom pairs
C = ConstraintMatrix(speaker_turn_scores, threshold=1.0).compute_diagonals()

# Soft constraints (recommended for noisy neural turn detectors)
soft_labels = SpectralClusterer.from_preset("diarization_constrained").predict(
    embeddings, constraint_matrix=C, sample_weight=durations)

# Hard constraints (100% transitive Must-Link + 100% feasible Cannot-Link guarantee)
hard_labels = SpectralClusterer.from_preset("diarization_hard_constrained").predict(
    embeddings, constraint_matrix=C, sample_weight=durations)
```

### 3. Real-Time Streaming Speaker Diarization

```python
from spectralcluster import MultiStageClusterer

# Vectorized WeightedWard; optional recluster_every=5 for <0.05 ms median steps
stream_clusterer = MultiStageClusterer.from_preset("diarization", recluster_every=5)
for embedding in embedding_stream:
  labels = stream_clusterer.streaming_predict(embedding)
final_labels = stream_clusterer.flush()  # exact full-precision final pass
```

### 4. General-Purpose Auto-K Clustering

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("general")  # No n_clusters required!
labels = clusterer.fit_predict(X)
```

### 5. Exact Paper Reproductions

```python
from spectralcluster import MultiStageClusterer, SpectralClusterer

icassp18 = SpectralClusterer.from_preset("icassp2018")       # Wang et al., ICASSP 2018
nme19    = SpectralClusterer.from_preset("nme2019")          # Park et al., IEEE SPL 2019
turn22   = SpectralClusterer.from_preset("turntodiarize")    # Xia et al., ICASSP 2022
ms22     = MultiStageClusterer.from_preset("multistage2022") # Wang et al., arXiv:2210.13690
```

---

## Headline Benchmarks

Real speaker embeddings extracted with [FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker) ONNX on full **AMI Test** (16 meetings, ~9.1 h) and **VoxConverse Dev** (60 sessions, 1–17 speakers), plus 8 standard non-audio benchmarks:

| Benchmark | `SpectralCluster v1.1` | Best Baseline | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **AMI IHM** *(16 full mtgs, close-talk)* | **2.11% DER** *(Auto-K, 93.8% exact)* | 3.16% *(sklearn Spectral, Oracle-K)* | **2.9× faster** than sklearn; **39× faster** than Turn-to-Diarize |
| **AMI SDM** *(16 full mtgs, far-field)* | **4.62% DER** *(Auto-K)* · **3.30%** *(Oracle-K)* | 5.52% *(sklearn Oracle-K)* · 8.20% *(v1.0 Auto-K)* | `diarization_farfield` (pure-NumPy **VBx**): Auto-K beats Oracle-K sklearn! |
| **VoxConverse** *(60 sessions, 1–17 spks)* | **1.15% DER** *(Auto-K, 73.3% exact)* | 1.98% *(AHC)* · 4.03% *(HDBSCAN)* · 9.09% *(sklearn)* | Handles 1–17 speakers cleanly with sparse vMF + `RegularizedRatio` |
| **Enrolled Anchor Clustering** *(IHM / SDM)* | **98.66% / 94.05% Acc** *(3.05% / 6.28% DER)* | 93.58% / 64.52% Acc *(17.51% / 35.34% DER)* | **+29.5 pp** far-field accuracy vs per-frame cosine; `0.803` overlap ROC-AUC |
| **Turn-Level Constrained** *(AMI / VoxC)* | **2.25% / 2.11% DER** *(100% ML & CL sat)* | 6.88% / 10.39% *(Legacy Turn-to-Diarize)* | Soft mode achieves **3.66% / 1.89% DER**; 100% pass on adversarial ML/CL |
| **Streaming Multi-Stage** *(AMI IHM, 16 mtgs)* | **2.63% DER** *(0.03 ms med / 0.12% flicker)* | 13.49% *(CompleteLinkage)* · 20.5 ms *(v1.0 Ward)* | Vectorized `WeightedWard` + `recluster_every=5` (2.35× lower stride-1 P95) |
| **General Auto-K** *(8 non-audio datasets)* | **0.8512 ARI / 0.8662 NMI** *(Auto-K)* | 0.8159 ARI *(sklearn Spectral, Oracle-K)* | Beats Oracle-K sklearn Spectral & AHC (`K-MAE = 0.12`, 7/8 exact K) |
| **Large-Scale Scaling** *(N=50k / 9.1h AMI)* | **316 ms** *(N=50k, ARI=0.999)* · **341 ms** *(9.1h)* | 975 ms at N=5k *(sklearn)* · 4,380 ms at N=2k *(v0.2)* | `diarization_large` (`NystromOptions` Sparse LSC): **16× faster** than sklearn at N=5k |

Full benchmark tables and methodology: **[guides/BENCHMARKS.md](https://github.com/wq2012/SpectralCluster/blob/master/guides/BENCHMARKS.md)**.

---

## Documentation and Guides

- **[Interactive Colab Quickstart](https://colab.research.google.com/github/wq2012/SpectralCluster/blob/master/notebooks/spectralcluster_quickstart.ipynb)** — Zero-setup notebook covering Auto-K close-talk, far-field pure-NumPy VBx, soft vs. 100% hard constraints, enrolled speakers, overlap top-K, `N=20,000` Sparse LSC, strided streaming, and non-audio Auto-K.
- **[Speaker Diarization Guide](https://github.com/wq2012/SpectralCluster/blob/master/guides/DIARIZATION.md)** — Close-talk, far-field (AMI SDM), duration-weighted turns, soft vs. hard constraints, and end-to-end open-source pipeline.
- **[Streaming Multi-Stage Guide](https://github.com/wq2012/SpectralCluster/blob/master/guides/STREAMING.md)** — Bounded-memory `MultiStageClusterer`, `WeightedWard` vs. `CompleteLinkage`, and latency/memory tuning.
- **[Algorithms & Math Reference](https://github.com/wq2012/SpectralCluster/blob/master/guides/ALGORITHMS.md)** — Affinity kernels, Laplacians, exact symmetric/connected-component eigensolvers, Auto-K criteria, discretization, and hard constraint enforcement.
- **[Full Benchmarks](https://github.com/wq2012/SpectralCluster/blob/master/guides/BENCHMARKS.md)** — Complete single-thread tables across AMI IHM/SDM, VoxConverse, adversarial constraints, streaming, general Auto-K, and `v0.2.24` vs. `v1.0.0` scaling.
- **[Migration Guide (v0.2.x → v1.1.0)](https://github.com/wq2012/SpectralCluster/blob/master/guides/MIGRATION.md)** — Backwards-compatibility guarantees and upgrade recipes.
- **[Changelog](https://github.com/wq2012/SpectralCluster/blob/master/CHANGELOG.md)** — Full version history from `v0.1.0` to `v1.1.0`.
- **[API Reference (`pdoc`)](https://wq2012.github.io/SpectralCluster)** — Auto-generated module documentation.

---

## Release History

| Version | Date | Highlights |
| :--- | :---: | :--- |
| **[v1.1.0](https://github.com/wq2012/SpectralCluster/releases/tag/v1.1.0)** | 2027-01-02 | Pure-NumPy **VBx HMM** (`diarization_farfield`, cutting AMI SDM Auto-K DER 44% to `4.62%` / Oracle-K `3.30%`), `predict_with_enrollment`, `predict_proba` & `predict_top_k` (`0.803` overlap AUC), O(Nm) Sparse LSC (`diarization_large`, `N=50k` in `316 ms`), pluggable ANN `neighbors_fn`, vectorized `WeightedWard` (`2.68×` faster), and strided `recluster_every` streaming (`0.03 ms` med / `0.12%` flicker) |
| **[v1.0.0](https://github.com/wq2012/SpectralCluster/releases/tag/v1.0.0)** | 2027-01-02 | Sparse vMF & `SelfTuning` affinities, `RegularizedRatio` & `AlignmentCost`, `ClusterQR`, full-graph 100% hard ML/CL constraints, `WeightedWard` streaming (Issue #50 fix), 4×–11.3× speedups, `from_preset`, `scikit-learn` estimator API, 96% test coverage, and 100% `v0.2.x` compatibility |
| **v0.2.23 – v0.2.24** | 2026-10-28 | `pyproject.toml` / `py.typed`, `fit_predict`, `predict_with_affinity`, `IntegrationType.Smooth` default, Cannot-Link support, and `eigh` speedup |
| **v0.2.19 – v0.2.20** | 2023-07 – 08 | Streaming `MultiStageClusterer` (`arXiv:2210.13690`) and Hungarian/OrderBased deflickering |
| **v0.2.5 – v0.2.16** | 2022-05 – 10 | `FallbackClusterer`, single-cluster detection (`AffinityStd` / `AffinityGmmBic`), `max_spectral_size`, and NME-SC `AutoTuneProxy` |
| **v0.2.0 – v0.2.4** | 2021-07 – 09 | `LaplacianType`, `AutoTune`, Turn-to-Diarize constraints (`arXiv:2109.11641`), and custom affinity/discretizer hooks |
| **v0.1.0** | 2020-06-29 | Initial PyPI release implementing ICASSP 2018 refined-affinity spectral clustering |

See **[CHANGELOG.md](https://github.com/wq2012/SpectralCluster/blob/master/CHANGELOG.md)** for full release notes.

---

## Video Walkthroughs

[![youtube_screenshot_icassp2018](https://raw.githubusercontent.com/wq2012/SpectralCluster/master/resources/youtube_screenshot_icassp2018.jpg)](https://youtu.be/pjxGPZQeeO4)
[![youtube_screenshot_icassp2022](https://raw.githubusercontent.com/wq2012/SpectralCluster/master/resources/youtube_screenshot_icassp2022.png)](https://youtu.be/U79Aw1ky7ag)

---

## Related Open-Source Ecosystem

- **Speaker Embeddings**: [FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker) (`pip install flaxspeaker`)
- **Segmentation & Speaker Change Detection**: [FlaxSegment](https://github.com/wq2012/FlaxSegment) (`pip install flaxsegment`), [diarizers](https://github.com/diarizers-community/diarizers) (`pip install diarizers`)
- **Target Speaker Extraction & AEC Frontend**: [voicefilter-lite](https://github.com/wq2012/voicefilter-lite) (`pip install vflite`)
- **Supervised & LLM Diarization**: [uis-rnn](https://github.com/google/uis-rnn), [DiarizationLM](https://arxiv.org/abs/2401.03506)
- **Evaluation & Resources**: [SimpleDER](https://github.com/wq2012/SimpleDER), [mdeval](https://github.com/wq2012/mdeval), [awesome-diarization](https://github.com/wq2012/awesome-diarization), [Udemy Diarization Course](https://www.udemy.com/course/diarization/?referralCode=21D7CC0AEABB7FE3680F)

---

## Citations

If you use `SpectralCluster` in your research, please cite the relevant papers (see also [`CITATION.cff`](https://github.com/wq2012/SpectralCluster/blob/master/CITATION.cff)):

```bibtex
@inproceedings{wang2018speaker,
  title={{Speaker Diarization with LSTM}},
  author={Wang, Quan and Downey, Carlton and Wan, Li and Mansfield, Philip Andrew and Moreno, Ignacio Lopez},
  booktitle={2018 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={5239--5243},
  year={2018},
  organization={IEEE}
}

@inproceedings{xia2022turn,
  title={{Turn-to-Diarize: Online Speaker Diarization Constrained by Transformer Transducer Speaker Turn Detection}},
  author={Wei Xia and Han Lu and Quan Wang and Anshuman Tripathi and Yiling Huang and Ignacio Lopez Moreno and Hasim Sak},
  booktitle={2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={8077--8081},
  year={2022},
  organization={IEEE}
}

@article{wang2022highly,
  title={Highly Efficient Real-Time Streaming and Fully On-Device Speaker Diarization with Multi-Stage Clustering},
  author={Quan Wang and Yiling Huang and Han Lu and Guanlong Zhao and Ignacio Lopez Moreno},
  journal={arXiv:2210.13690},
  year={2022}
}
```

> **Disclaimer**: This is an independent open-source Python implementation—not a Google product and not the original internal C++ implementation used in the papers above.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=wq2012/SpectralCluster&type=Date)](https://star-history.com/#wq2012/SpectralCluster&Date)
