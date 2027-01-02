# Speaker Diarization Guide

`SpectralCluster` was built for production and research speaker diarization—supporting window-level, turn-level, duration-weighted, soft/hard constrained, far-field, single-speaker, and real-time streaming pipelines.

---

## 1. Offline Sliding-Window Diarization

Given L2-normalized or raw speaker embeddings of shape `(n_windows, dim)` (e.g., 1.5s window / 0.75s hop extracted by a speaker encoder):

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(embeddings)
print(f"Estimated speakers: {clusterer.n_clusters_}")
```

- Automatically handles **1 to 15 speakers** (override with `min_clusters=...`, `max_clusters=...`).
- If the true speaker count $K$ is known in advance, pin both bounds: `SpectralClusterer.from_preset("diarization", min_clusters=K, max_clusters=K)`.
- Handles degenerate inputs (`N=0`, `N=1`, identical embeddings, single-speaker recordings) without crashes.

### Far-Field & Reverberant Meetings (e.g. AMI SDM)

Reverberant single-distant-microphone (SDM) embeddings exhibit wider, speaker-dependent intra-cluster variance and isolated noisy frames. In `v1.1.0`, the dedicated `"diarization_farfield"` preset combines Zelnik-Manor & Perona local cosine scaling with pure-NumPy Variational Bayes HMM (`VbxOptions`) temporal smoothing and automatic Bayesian speaker pruning:

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization_farfield")
labels = clusterer.predict(embeddings)
proba = clusterer.proba_  # exact VBx HMM posterior responsibilities
```

You can also invoke standalone pure-NumPy VBx refinement on any initial labels via `vbx_refine(embeddings, init_labels, options=VbxOptions(...))` or `vbx_refine_with_proba(...)` (set `p_loop=0.0` for order-invariant VB-GMM refinement).

---

## 2. Turn-Level & Duration-Weighted Diarization

When clustering variable-length speaker turns (from VAD, speaker change detection, or ASR utterance boundaries), short backchannels ("uh-huh", 0.3s) have much noisier embeddings than 5-second turns. Passing turn durations via `sample_weight` downweights noisy micro-turns:

```python
import numpy as np
from spectralcluster import SpectralClusterer

durations = np.clip(turn_ends - turn_starts, 0.1, 15.0)
clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(turn_embeddings, sample_weight=durations)
```

---

## 3. Constrained Diarization: Soft vs. Hard Constraints

Pairwise constraints are passed as a symmetric matrix `C` of shape `(N, N)` with entries in `[-1, 1]` (`+1` = Must-Link / same speaker, `-1` = Cannot-Link / different speakers, `0` = unconstrained). Sequential turn detector scores convert directly via `ConstraintMatrix`:

```python
from spectralcluster import ConstraintMatrix

# score == 0 -> Must-Link (+1); score > threshold -> Cannot-Link (-1)
C = ConstraintMatrix(speaker_turn_scores, threshold=1.0).compute_diagonals()
```

### When to use Soft Constraints (`"diarization_constrained"`)
Use **soft** constraints when turn signals come from a **noisy neural detector** (where false alarms or misses occur):

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization_constrained")
labels = clusterer.predict(turn_embeddings, constraint_matrix=C, sample_weight=durations)
```

Sparse-native smooth affinity integration scales positive links to the graph's median edge weight, improving DER when turn signals are accurate while remaining robust even under noisy detectors.

### When to use Hard Constraints (`"diarization_hard_constrained"`)
Use **hard** constraints when Must-Link / Cannot-Link pairs are **high-confidence or exact**—such as:
- **Overlap / multi-channel Cannot-Links**: simultaneous speech from two separated streams or channels cannot belong to the same speaker.
- **Human-in-the-loop / active learning corrections**: reviewer-verified same-speaker or different-speaker pairs.
- **Same-utterance Must-Links**: chunks belonging to a verified continuous single-speaker turn.

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization_hard_constrained")
labels = clusterer.predict(turn_embeddings, constraint_matrix=C, sample_weight=durations)
```

Hard mode mathematically guarantees **100% Must-Link satisfaction** (including multi-hop transitivity via full-graph spectral pooling onto ML super-nodes, preserving $k$-NN geometry even on short sessions) and **100% feasible Cannot-Link satisfaction** (via transitive CL edge zeroing + weighted minimum-cost repair + margin-ordered DSATUR + bounded backtracking), raising a clear `ValueError` on contradictory or mathematically infeasible constraints.

---

## 4. Enrolled Anchor-Speaker Clustering (`predict_with_enrollment`, `v1.1.0`)

When one or more participants have pre-enrolled voiceprints (single vector or multiple utterances per speaker), `predict_with_enrollment` clusters the full recording with Auto-$K$ and runs optimal threshold-gated Hungarian matching:

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization")  # or "diarization_farfield"
labels, label_to_name = clusterer.predict_with_enrollment(
    embeddings,
    enrollment_embeddings={
        "Alice": alice_enrollment_utts,  # shape (n_utts, dim) -> auto-averaged
        "Bob": bob_voiceprint,           # shape (dim,)
        "Charlie": charlie_voiceprint,   # absent from recording -> 0 false alarms
    },
    enrollment_threshold=0.50,
)
# Present enrolled speakers -> IDs 0..M-1; unenrolled speakers -> "unknown_0", ...
```

---

## 5. Soft Probabilities & Overlap-Aware Top-k (`predict_proba`, `predict_top_k`, `v1.1.0`)

For overlapping speech detection or downstream confidence weighting, call `predict_proba` or `predict_top_k`:

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization_farfield")  # or "diarization"
proba = clusterer.predict_proba(embeddings)  # shape (n_samples, n_clusters)

# Secondary speakers below min_prob receive label -1; above min_prob flag overlap
top_labels, top_probs = clusterer.predict_top_k(embeddings, top_k=2, min_prob=0.25)
overlap_frames = top_labels[:, 1] >= 0
```

---

## 6. Multi-Hour Audio & Pluggable ANN Backends (`v1.1.0`)

For multi-hour recordings or large offline corpora ($N \ge 2{,}500$), use `"diarization_large"` ($O(Nm)$ Sparse Landmark Spectral Clustering):

```python
from spectralcluster import NystromOptions, SpectralClusterer

# Activates Sparse LSC automatically when N >= 2,500; exact sparse vMF below
clusterer = SpectralClusterer.from_preset("diarization_large")
labels = clusterer.predict(multi_hour_embeddings)

# Or customize landmark count / threshold explicitly
custom = SpectralClusterer.from_preset(
    "diarization_large",
    nystrom_options=NystromOptions(n_landmarks=400, n_anchor_neighbors=15, min_samples=2000),
)
```

For exact graph affinities with external ANN libraries (`faiss`, `hnswlib`, `pynndescent`), pass `neighbors_fn(embeddings, k) -> (distances, indices)` to `compute_vmf_affinity`, `compute_self_tuning_affinity`, or `compute_knn_affinity`.

---

## 7. End-to-End Open-Source Diarization Ecosystem

`SpectralCluster` pairs seamlessly with open-source speaker embedding, segmentation, and evaluation toolkits:

- **Speaker Embeddings**: [FlaxSpeaker](https://github.com/wq2012/FlaxSpeaker) (`pip install flaxspeaker`, Apache-2.0 ERes2Net/Conformer ONNX/TFLite models), WeSpeaker, SpeechBrain.
- **Segmentation & Speaker Turn Detection**: [FlaxSegment](https://github.com/wq2012/FlaxSegment) (`pip install flaxsegment`) and [diarizers](https://github.com/diarizers-community/diarizers) (`pip install diarizers`).
- **Speech Enhancement / Target Speaker Extraction Frontend**: [voicefilter-lite](https://github.com/wq2012/voicefilter-lite) (`pip install vflite`).
- **DER Evaluation**: [SimpleDER](https://github.com/wq2012/SimpleDER) (`pip install simpleder`) and [mdeval](https://github.com/wq2012/mdeval).
- **Curated Literature**: [awesome-diarization](https://github.com/wq2012/awesome-diarization).
