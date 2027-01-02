# SpectralCluster

[![Python application](https://github.com/wq2012/SpectralCluster/workflows/Python%20application/badge.svg)](https://github.com/wq2012/SpectralCluster/actions)
[![PyPI Version](https://img.shields.io/pypi/v/spectralcluster.svg)](https://pypi.org/project/spectralcluster/)
[![Python Versions](https://img.shields.io/pypi/pyversions/spectralcluster.svg)](https://pypi.org/project/spectralcluster/)
[![Downloads](https://static.pepy.tech/badge/spectralcluster)](https://www.pepy.tech/projects/spectralcluster)
[![codecov](https://codecov.io/gh/wq2012/SpectralCluster/branch/master/graph/badge.svg)](https://codecov.io/gh/wq2012/SpectralCluster)
[![API Documentation](https://img.shields.io/badge/api-documentation-blue.svg)](https://wq2012.github.io/SpectralCluster)

Fast, pure-NumPy/SciPy **Auto-K**, **Constrained (Soft & Hard)**, and **Real-Time Streaming** Spectral Clustering in Python — engineered first for **Speaker Diarization** and generalized for **arbitrary tabular, manifold, and embedding clustering**.

- **100% Backwards-Compatible (`v1.0.0`)**: Bare `SpectralClusterer()`, `MultiStageClusterer(...)`, and exact paper configs (`icassp2018`, `turntodiarize`, `nme2019`, `multistage2022`) work identically to `v0.2.x` while running **4×–11× faster**.
- **Wins Head-to-Head on Quality & Speed**: Auto-K `preset("diarization")` beats Oracle-K `scikit-learn` `SpectralClustering`, `HDBSCAN`, `AHC`, and legacy presets across AMI IHM, AMI SDM far-field, VoxConverse, and 8 general clustering benchmarks.
- **Zero Heavy Dependencies**: Only `numpy`, `scipy`, and `scikit-learn`. Full `scikit-learn` estimator compatibility (`fit`, `fit_predict`, `get_params`, `set_params`, `clone`).

![refinement](https://raw.githubusercontent.com/wq2012/SpectralCluster/master/resources/refinement.png)

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
  - [1. Offline Speaker Diarization](#1-offline-speaker-diarization-auto-k-115-speakers)
  - [2. Constrained Clustering (Soft vs. Hard)](#2-constrained-clustering-soft-vs-100-enforced-hard-mlcl)
  - [3. Real-Time Streaming Speaker Diarization](#3-real-time-streaming-speaker-diarization-weightedward-multi-stage)
  - [4. General-Purpose Auto-K Clustering](#4-general-purpose-auto-k-clustering-scikit-learn-compatible)
  - [5. Exact Paper Reproductions](#5-exact-paper-reproductions)
- [Headline Benchmark Highlights](#headline-benchmark-highlights-single-cpu-thread)
- [Documentation & Guides](#documentation--guides)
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

### 1. Offline Speaker Diarization (Auto-K, 1–15 Speakers)

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(embeddings)  # shape: (n_samples, n_features)
print(clusterer.n_clusters_)            # estimated speaker count
```

*For reverberant far-field audio (e.g., AMI SDM) or duration-weighted turns (`sample_weight`), see [guides/DIARIZATION.md](https://github.com/wq2012/SpectralCluster/blob/master/guides/DIARIZATION.md).*

### 2. Constrained Clustering (Soft vs. 100% Enforced Hard ML/CL)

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

### 3. Real-Time Streaming Speaker Diarization (WeightedWard Multi-Stage)

```python
from spectralcluster import MultiStageClusterer

stream_clusterer = MultiStageClusterer.from_preset("diarization")
for embedding in embedding_stream:
  labels = stream_clusterer.streaming_predict(embedding)
```

### 4. General-Purpose Auto-K Clustering (scikit-learn Compatible)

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

## Headline Benchmark Highlights (Single CPU Thread)

Real speaker embeddings extracted with [FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker) ONNX on full **AMI Test** (16 meetings, ~9.1 h) and **VoxConverse Dev** (60 sessions, 1–17 speakers), plus 8 standard non-audio benchmarks:

| Benchmark | `SpectralCluster v1.0` | Best Baseline | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **AMI IHM** *(16 full mtgs, close-talk)* | **2.11% DER** *(Auto-K, 93.8% exact)* | 3.16% *(sklearn Spectral, Oracle-K)* | **2.9× faster** than sklearn; **39× faster** than Turn-to-Diarize |
| **AMI SDM** *(16 full mtgs, far-field)* | **4.70% DER** *(Oracle-K)* · **8.20%** *(Auto-K)* | 5.52% *(Oracle-K)* · 15.78% *(Auto-K)* | Local-scale `SelfTuning(metric="cosine")`, **3.4× faster** than sklearn |
| **VoxConverse** *(60 sessions, 1–17 spks)* | **1.15% DER** *(Auto-K, 73.3% exact)* | 1.98% *(AHC)* · 4.03% *(HDBSCAN)* · 9.09% *(sklearn)* | Handles 1–17 speakers cleanly with sparse vMF + `RegularizedRatio` |
| **Turn-Level Constrained** *(AMI / VoxC)* | **2.25% / 2.11% DER** *(100% ML & CL sat)* | 6.88% / 10.39% *(Legacy Turn-to-Diarize)* | Soft mode achieves **3.66% / 1.89% DER**; 100% pass on adversarial ML/CL |
| **Streaming Multi-Stage** *(AMI IHM, 16 mtgs)* | **2.63% DER** *(`WeightedWard`, 20.5 ms/step)* | 13.49% *(Legacy `CompleteLinkage`)* | Within **0.52%** of unbounded offline (`2.11%`); **5.1× lower DER** |
| **General Auto-K** *(8 non-audio datasets)* | **0.8512 ARI / 0.8662 NMI** *(Auto-K)* | 0.8159 ARI *(sklearn Spectral, Oracle-K)* | Beats Oracle-K sklearn Spectral & AHC (`K-MAE = 0.12`, 7/8 exact K) |
| **Scaling (N=2,000)** | **56.0 ms** *(`diarization`)* · **387 ms** *(`icassp18`)* | 109.6 ms *(sklearn)* · 4,380 ms *(`v0.2.24`)* | **11.3× faster** `icassp2018`; **2.0×–2.9× faster** than sklearn |

Full 6-table results and methodology: **[guides/BENCHMARKS.md](https://github.com/wq2012/SpectralCluster/blob/master/guides/BENCHMARKS.md)**.

---

## Documentation & Guides

- **[Speaker Diarization Guide](https://github.com/wq2012/SpectralCluster/blob/master/guides/DIARIZATION.md)** — Close-talk, far-field (AMI SDM), duration-weighted turns, soft vs. hard constraints, and end-to-end open-source pipeline.
- **[Streaming Multi-Stage Guide](https://github.com/wq2012/SpectralCluster/blob/master/guides/STREAMING.md)** — Bounded-memory `MultiStageClusterer`, `WeightedWard` vs. `CompleteLinkage`, and latency/memory tuning.
- **[Algorithms & Math Reference](https://github.com/wq2012/SpectralCluster/blob/master/guides/ALGORITHMS.md)** — Affinity kernels, Laplacians, exact symmetric/connected-component eigensolvers, Auto-K criteria, discretization, and hard constraint enforcement.
- **[Full Benchmarks](https://github.com/wq2012/SpectralCluster/blob/master/guides/BENCHMARKS.md)** — Complete single-thread tables across AMI IHM/SDM, VoxConverse, adversarial constraints, streaming, general Auto-K, and `v0.2.24` vs. `v1.0.0` scaling.
- **[Migration Guide (v0.2.x → v1.0.0)](https://github.com/wq2012/SpectralCluster/blob/master/guides/MIGRATION.md)** — Backwards-compatibility guarantees and upgrade recipes.
- **[Changelog](https://github.com/wq2012/SpectralCluster/blob/master/CHANGELOG.md)** — Full version history from `v0.1.0` to `v1.0.0`.
- **[API Reference (`pdoc`)](https://wq2012.github.io/SpectralCluster)** — Auto-generated module documentation.

---

## Release History

| Version | Date | Highlights |
| :--- | :---: | :--- |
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
