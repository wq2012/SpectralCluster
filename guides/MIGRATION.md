# Migration Guide: v0.2.x → v1.0.0 → v1.1.0

`SpectralCluster v1.1.0` is **100% backwards-compatible** with `v0.2.x` and `v1.0.0`. Every existing import, enum, constructor signature, and paper configuration works unchanged—including bare zero-argument `SpectralClusterer()` and `MultiStageClusterer(...)`.

---

## 1. What Stays Unchanged

- Bare `SpectralClusterer()` keeps the exact `v0.2.x` constructor defaults.
- `configs.icassp2018_clusterer` and `configs.turntodiarize_clusterer` preserve exact paper behavior (now significantly faster via mathematically equivalent symmetric eigensolver reductions and Cholesky E2CP).
- Bare `MultiStageClusterer(main_clusterer, ...)` keeps `CompleteLinkage` and `weighted_compression=False` by default.
- All public symbols in `spectralcluster` remain exported at the top level.

---

## 2. Recommended Upgrades for New Code

### Offline Speaker Diarization (Close-Talk & Broadcast)

```python
# Before (v0.2.x — slow dense AutoTune or fixed ICASSP 2018)
from spectralcluster import configs
labels = configs.icassp2018_clusterer.predict(embeddings)

# After (v1.0.0 — sparse vMF k-NN + RegularizedRatio + ClusterQR)
from spectralcluster import SpectralClusterer
clusterer = SpectralClusterer.from_preset("diarization")
labels = clusterer.predict(embeddings)
```

For reverberant **far-field** meetings (e.g., AMI SDM), use the built-in `v1.1.0` `"diarization_farfield"` preset (sparse local-scale cosine `SelfTuning` + pure-NumPy Variational Bayes HMM refinement):

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization_farfield")
labels = clusterer.predict(embeddings)
proba = clusterer.proba_  # calibrated VBx HMM posteriors (n_samples, n_clusters)
```

### Soft Probabilities, Overlap Top-k, and Enrolled Speakers (`v1.1.0`)

```python
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("diarization")

# Calibrated soft cluster probabilities & overlap-aware top-2 speakers
proba = clusterer.predict_proba(embeddings)
top_labels, top_probs = clusterer.predict_top_k(embeddings, top_k=2, min_prob=0.25)

# Semi-supervised enrolled anchor speakers + automatic unknown discovery
labels, names = clusterer.predict_with_enrollment(
    embeddings,
    enrollment_embeddings={"Alice": alice_utts, "Bob": bob_vec},
    enrollment_threshold=0.50,
)
```

### Multi-Hour / Large-Scale Offline Audio (`v1.1.0`)

```python
from spectralcluster import SpectralClusterer

# Automatically switches to O(N * m) Sparse LSC when N >= 2,500
clusterer = SpectralClusterer.from_preset("diarization_large")
labels = clusterer.predict(embeddings_50k)
```

### Constrained Clustering (Soft vs. Hard)

- **Noisy constraints** (e.g., neural speaker-turn detector scores):
  ```python
  clusterer = SpectralClusterer.from_preset("diarization_constrained")
  labels = clusterer.predict(embeddings, constraint_matrix=C)
  ```
- **Trusted / exact Must-Link & Cannot-Link constraints** (100% enforcement):
  ```python
  clusterer = SpectralClusterer.from_preset("diarization_hard_constrained")
  labels = clusterer.predict(embeddings, constraint_matrix=C)
  ```
- **Existing `ConstraintOptions` with hard enforcement**:
  Add `enforce_hard_constraints=True` to any `ConstraintOptions(...)` (works with `ConstraintPropagation`, `NormalizedConstraintPropagation`, `AffinityIntegration`, and `AutoTune`).
- **Behavioral improvement when `constraint_options=None`**: Previously, calling `predict(X, constraint_matrix=C)` without configuring `constraint_options` silently ignored `C`. In `v1.0.0`, this emits a non-blocking `UserWarning` and automatically enables `HardConstrained`.

### Streaming Speaker Diarization (`MultiStageClusterer`)

```python
# Before (v0.2.x — unweighted CompleteLinkage could degrade on long streams)
from spectralcluster import Deflicker, MultiStageClusterer, SpectralClusterer
ms = MultiStageClusterer(SpectralClusterer(), L=50, U1=200, U2=400, deflicker=Deflicker.Hungarian)

# After (v1.1.0 — vectorized WeightedWard + optional ultra-low-latency stride)
from spectralcluster import MultiStageClusterer
ms = MultiStageClusterer.from_preset("diarization", recluster_every=5)
labels = ms.streaming_predict_sequence(embeddings)  # auto-flushes final pass
```

### General-Purpose Auto-$K$ Clustering & `scikit-learn` Estimator API

```python
from sklearn.base import clone
from spectralcluster import SpectralClusterer

clusterer = SpectralClusterer.from_preset("general")  # No n_clusters needed!
labels = clusterer.fit_predict(X)
print(clusterer.n_clusters_, clusterer.labels_)
cloned = clone(clusterer)
```

---

## 3. Preset Reference

| Preset | Purpose | Auto-$K$ | Speed |
| :--- | :--- | :--- | :--- |
| `"diarization"` | Offline close-talk/broadcast speaker diarization (`vMF` + `RegularizedRatio` + `ClusterQR`) | Yes ($1 \dots 15$) | Fast (sparse) |
| `"diarization_farfield"` | Far-field / reverberant diarization (`SelfTuning-cos` + pure-NumPy VBx HMM) | Yes ($1 \dots 15$) | Fast (sparse + $O(NK)$ HMM) |
| `"diarization_large"` | Multi-hour / large-scale corpora ($N \ge 2{,}500$ via $O(Nm)$ Sparse LSC; exact vMF below) | Yes ($1 \dots 15$) | Ultra-fast ($O(Nm)$) |
| `"diarization_constrained"` | Soft-constrained diarization for noisy turn detectors | Yes ($1 \dots 15$) | Fast (sparse) |
| `"diarization_hard_constrained"` | Hard ML/CL-enforced diarization & constrained clustering | Yes ($1 \dots 15$) | Fast (sparse) |
| `"general"` | General-purpose tabular/manifold/embedding Auto-$K$ (`SelfTuning` + `AlignmentCost` + `ClusterQR`) | Yes ($2 \dots 15$) | Fast (sparse) |
| `"icassp2018"` | Exact Wang et al. (ICASSP 2018) paper reproduction | Yes ($2 \dots 7$) | Accelerated (dense) |
| `"turntodiarize"` | Exact Xia et al. (ICASSP 2022) paper reproduction | Yes ($2 \dots 7$) | Dense AutoTune |
| `"nme2019"` | Exact Park et al. (IEEE SPL 2019) NME-SC reproduction | Yes ($2 \dots 8$) | Dense AutoTune |
