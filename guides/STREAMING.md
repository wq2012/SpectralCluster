# Real-Time Streaming Multi-Stage Clustering Guide

`MultiStageClusterer` implements bounded-memory, low-latency streaming speaker diarization ([Wang et al., 2022](https://arxiv.org/abs/2210.13690)) with two major upgrades—**Vectorized Weighted Spherical Ward Compression (`PreClustererType.WeightedWard`)** and optional **Strided Re-Clustering (`recluster_every` + `flush()`)**—that close the long-stream quality gap against unbounded offline clustering while achieving sub-millisecond median step latency.

---

## 1. Quick Start

```python
from spectralcluster import MultiStageClusterer

# Recommended preset: vectorized WeightedWard + vMF diarization + Hungarian deflicker
# Set recluster_every=5 (or 10) for <0.05 ms median steps and 6-8x lower flicker
clusterer = MultiStageClusterer.from_preset("diarization", recluster_every=5)

# Stream one embedding at a time (each call returns labels for all past steps)
for emb in stream_of_embeddings:
  labels = clusterer.streaming_predict(emb)

# Optional end-of-stream flush guarantees identical final labels to recluster_every=1
final_labels = clusterer.flush()

# Or stream a full array cleanly (auto-flushes at the end)
labels = clusterer.streaming_predict_sequence(embeddings)
```

### Streaming with Speaker-Turn Constraints

Pass per-turn change scores from a streaming speaker-turn detector (such as [FlaxSegment](https://github.com/wq2012/FlaxSegment) or [diarizers](https://github.com/diarizers-community/diarizers)):

```python
from spectralcluster import MultiStageClusterer

clusterer = MultiStageClusterer.from_preset("diarization_constrained")
for emb, turn_score in zip(turn_embeddings, speaker_turn_scores):
  labels = clusterer.streaming_predict(emb, speaker_turn_score=turn_score)
```

---

## 2. How Multi-Stage Compression Works (and Why `WeightedWard` Matters)

In `MultiStageClusterer(L, U1, U2)`:
1. **Fallback stage (`N < L`)**: Runs fast Agglomerative clustering (`fallback_threshold`) until enough context accumulates.
2. **Main stage (`L <= N <= U1`)**: Runs the spectral clusterer directly on all cached embeddings.
3. **Pre-clustering & dynamic compression (`N > U1`)**: When the cache exceeds `U1`, a pre-clusterer compresses cached centroids down to `U1` before feeding them to `main_clusterer`. Whenever the cache reaches `U2`, the compression is permanently committed so memory and per-step compute remain strictly bounded by $O(U_2^2)$ regardless of stream length.
4. **Deflickering (`Deflicker.Hungarian`)**: Solves the optimal label permutation against `previous_output` in $O(N + K^3)$ time so speaker IDs stay stable over time.

### Root Cause of Legacy Streaming Degradation (Issue #50)

When `CompleteLinkage` (unweighted complete-linkage AHC, the legacy `v0.2.x` default) runs repeated `U2 -> U1` dynamic compressions over a 30–60 minute meeting ($N \approx 2{,}500$ windows):
- All embeddings of a dominant speaker lie within a tight cosine radius, so unweighted `CompleteLinkage` merges them repeatedly into a single **mega-centroid** (e.g., on AMI meeting `ES2004c`, the top 4 centroids absorbed weights `[832, 339, 335, 301]`).
- Meanwhile, noisy overlap/boundary windows stay isolated as weight-1 outliers, hoarding over 70% of the `U1` cache slots (`257 / 350` slots had weight 1).
- Downstream spectral clustering then sees 1 node per real speaker surrounded by hundreds of outlier nodes, causing $K$ estimation and DER to collapse (`13.49%` DER on AMI IHM even with the `v1.0` main clusterer).

### Exact Lance-Williams `WeightedWard` Fix (`v1.0.0`)

`PreClustererType.WeightedWard` (`weighted_ward_compress`) tracks exact accumulated centroid masses $w_a$ across compressions and minimizes the weighted spherical Ward merge cost:

$$\Delta_{\text{Ward}}(a, b) = \frac{w_a w_b}{w_a + w_b} \|c_a - c_b\|^2$$

Because $\frac{w_a w_b}{w_a + w_b}$ grows linearly with mass, merging two already-heavy speaker centroids is heavily penalized relative to merging light centroids. Every speaker retains proportional centroid density across arbitrary stream durations:

| Corpus | Mode (`U1=200, U2=400`) | DER (%) ↓ | $K$-MAE ↓ | Exact $K$ ↑ | Step Med (ms) | Step Mean (ms) | Step P95 (ms) | Flicker (%) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMI IHM** *(16 full meetings, ~9.1 h)* | Unbounded Offline (`preset("diarization")`) | 2.11 | 0.12 | 93.8% | — | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 13.49 | 1.06 | 31.2% | 15.03 | — | 19.93 | 1.54% |
| | Streaming: `v1.0 WeightedWard` (`stride=1`) | 2.63 | 0.25 | 81.2% | 20.54 | — | 50.45 | 1.03% |
| | **Streaming: `v1.1 VecWard` (`stride=1`)** | **2.63** | **0.25** | **81.2%** | **14.65** | **14.60** | **21.45** | **0.78%** |
| | **Streaming: `v1.1 VecWard` (`recluster_every=5`)** | **2.63** | **0.25** | **81.2%** | **0.03** | **2.98** | **18.10** | **0.12%** |
| | **Streaming: `v1.1 VecWard` (`recluster_every=10`)** | **2.63** | **0.25** | **81.2%** | **0.02** | **1.52** | **14.95** | **0.10%** |
| **VoxConverse** *(60 sessions)* | Unbounded Offline (`preset("diarization")`) | 1.15 | 0.33 | 73.3% | — | — | — | — |
| | Streaming: Legacy `CompleteLinkage` | 1.80 | 0.75 | 63.3% | 6.37 | — | 19.29 | 0.12% |
| | **Streaming: `v1.1 VecWard` (`stride=1`)** | **1.40** | **0.62** | **66.7%** | 11.27 | 10.67 | 20.11 | 0.12% |
| | **Streaming: `v1.1 VecWard` (`recluster_every=5`)** | **1.40** | **0.62** | **66.7%** | **0.03** | **2.30** | **16.07** | **0.09%** |
| | **Streaming: `v1.1 VecWard` (`recluster_every=10`)** | **1.40** | **0.62** | **66.7%** | **0.02** | **1.20** | **11.87** | **0.09%** |

In `v1.1.0`, vectorizing `weighted_ward_compress` (`float32` BLAS `sgemm` + union-find + vectorized stale-row `argmin`) speeds up `400 -> 200` compression **2.68×** (`33.4 ms -> 12.45 ms`), slashing `stride=1` P95 latency **2.35×** (`50.45 ms -> 21.45 ms`). Setting `recluster_every=5` or `10` assigns intermediate frames in $O(K)$ via cached cluster centroids while committing identical `U2` compressions—yielding **0.02–0.03 ms median step latency**, **6.5×–7.8× lower flicker**, and **identical `2.63%` final DER** after `flush()`.

---

## 3. Tuning `L`, `U1`, `U2`, and `recluster_every`

| Use Case | Recommended Settings | Notes |
| :--- | :--- | :--- |
| Long meetings (exact every-step refresh) | `L=50, U1=200, U2=400, recluster_every=1` *(preset default)* | `14.65 ms` med / `21.45 ms` P95, `2.63% DER` on AMI IHM |
| Ultra-low-latency / mobile CPU | `L=50, U1=200, U2=400, recluster_every=5` *(or `10`)* | `0.02–0.03 ms` med, `0.10%–0.12%` flicker, identical `2.63% DER` after `flush()` |
| Exact `arXiv:2210.13690` paper reproduction | `MultiStageClusterer.from_preset("multistage2022")` | Legacy `CompleteLinkage` + `Turn-to-Diarize`, `L=50, U1=300, U2=600` |
