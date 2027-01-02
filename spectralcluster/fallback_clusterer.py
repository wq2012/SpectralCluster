"""In some cases, we use a fallback clusterer instead of spectral.

Spectral clustering exploits the global structure of the data. But there are
cases where spectral clustering does not work as well as some other simpler
clustering methods, such as when the number of embeddings is too small.

See this paper for more details:
Quan Wang, Yiling Huang, Han Lu, Guanlong Zhao, Ignacio Lopez Moreno,
"Highly Efficient Real-Time Streaming and Fully On-Device Speaker Diarization
with Multi-Stage Clustering", arXiv:2210.13690.
https://arxiv.org/abs/2210.13690
"""

from dataclasses import dataclass
import enum
import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from spectralcluster import naive_clusterer
from spectralcluster import utils
import typing


class SingleClusterCondition(enum.Enum):
  """Which condition do we use for deciding single-vs-multi cluster(s)."""

  # Fit affinity values with GMM with 1-vs-2 component(s), and use
  # Bayesian Information Criterion (BIC) to decide whether there are
  # at least two clusters.
  # Note that this approach does not require additional parameters.
  AffinityGmmBic = enum.auto()

  # If all affinities are larger than threshold, there is only a single cluster.
  AllAffinity = enum.auto()

  # If all neighboring affinities are larger than threshold, there is only
  # a single cluster.
  NeighborAffinity = enum.auto()

  # If the standard deviation of all affinities is smaller than threshold,
  # there is only a single cluster.
  AffinityStd = enum.auto()

  # Use fallback clusterer to make the decision. If fallback clusterer
  # finds multiple clusters, continue with spectral clusterer.
  FallbackClusterer = enum.auto()


class FallbackClustererType(enum.Enum):
  """Which fallback clusterer to use."""

  # AgglomerativeClustering from scikit-learn.
  Agglomerative = enum.auto()

  # Naive clustering, as described in the paper "Speaker diarization with LSTM".
  Naive = enum.auto()


@dataclass
class FallbackOptions:
  """Options for fallback options."""

  # We only run spectral clusterer if we have at least these many embeddings;
  # otherwise we run fallback clusterer.
  spectral_min_embeddings: int = 1

  # How do we decide single-vs-multi cluster(s).
  single_cluster_condition: SingleClusterCondition = (
      SingleClusterCondition.AffinityGmmBic)

  # Affinity threshold to decide whether there is only a single cluster.
  single_cluster_affinity_threshold: float = 0.75

  # When using AffinityGmmBic to make single-vs-multi cluster(s) decisions,
  # we only fit the GMM to the upper triangular matrix because the diagonal
  # and near-diagonal values might be very big. By default, we use a
  # value of 1 to only exclude diagonal values. But if embeddings are
  # extracted from overlapping sliding windows, this value could be larger
  # than 1.
  single_cluster_affinity_diagonal_offset: int = 1

  # Which fallback clusterer to use.
  fallback_clusterer_type: FallbackClustererType = (
      FallbackClustererType.Naive)

  # Threshold of agglomerative clustering.
  agglomerative_threshold: float = 0.5

  # Threshold for naive clusterer.
  naive_threshold: float = 0.5

  # Adaptation_threshold for naive clusterer.
  naive_adaptation_threshold: typing.Optional[float] = None

  # Random seed for GaussianMixture in AffinityGmmBic.
  random_state: int = 0

  # Optional maximum number of evenly subsampled points used by
  # check_single_cluster to keep single-speaker detection O(1) for large N.
  single_cluster_max_samples: typing.Optional[int] = None


class FallbackClusterer:
  """Fallback clusterer.

  The fallback clusterer is introduced in the multi-stage clustering paper
  (https://arxiv.org/abs/2210.13690). So far we simply use
  AgglomerativeClustering.
  """

  def __init__(self, options: FallbackOptions):
    """Initialization of the fallback clusterer.

    Args:
      options: an object of FallbackOptions
    """
    self.options = options
    if options.fallback_clusterer_type == FallbackClustererType.Agglomerative:
      self.clusterer = AgglomerativeClustering(
          n_clusters=None,
          metric="cosine",
          linkage="average",
          distance_threshold=options.agglomerative_threshold)
    elif options.fallback_clusterer_type == FallbackClustererType.Naive:
      self.clusterer = naive_clusterer.NaiveClusterer(
          threshold=options.naive_threshold,
          adaptation_threshold=options.naive_adaptation_threshold)
    else:
      raise ValueError("Unsupported fallback_clusterer_type")

  def predict(self, embeddings: np.ndarray) -> np.ndarray:
    return self.clusterer.fit_predict(embeddings)


def check_single_cluster(
    fallback_options: FallbackOptions,
    embeddings: typing.Optional[np.ndarray],
    affinity: typing.Optional[
        typing.Union[np.ndarray, sparse.spmatrix]]) -> bool:
  """Check whether this is only a single cluster.

  This function is only called when min_clusters==1.

  Args:
    fallback_options: an object of FallbackOptions
    embeddings: numpy array of shape (n_samples, n_features)
    affinity: dense or sparse affinity matrix of shape (n_samples, n_samples),
      or None when single_cluster_condition is FallbackClusterer

  Returns:
    a boolean, where True means there is only a single cluster
  """
  if affinity is not None:
    n = affinity.shape[0]
  elif embeddings is not None:
    n = embeddings.shape[0]
  else:
    raise ValueError("Either embeddings or affinity must be provided")
  max_samples = fallback_options.single_cluster_max_samples
  sub_idx = None
  if max_samples is not None and n > max_samples:
    sub_idx = np.linspace(0, n - 1, max_samples, dtype=int)

  if (fallback_options.single_cluster_condition ==
      SingleClusterCondition.FallbackClusterer):
    if embeddings is None:
      raise ValueError(
          "embeddings must be provided when single_cluster_condition is "
          "FallbackClusterer")
    sub_emb = embeddings[sub_idx] if sub_idx is not None else embeddings
    temp_clusterer = FallbackClusterer(fallback_options)
    temp_labels = temp_clusterer.predict(sub_emb)
    return bool(np.unique(temp_labels).size == 1)

  if affinity is None:
    raise ValueError(
        "affinity must be provided for single_cluster_condition={}".format(
            fallback_options.single_cluster_condition))

  # Materialize a dense affinity matrix (optionally subsampled) for
  # affinity-based single-cluster checks. For sparse k-NN affinities, compute
  # dense cosine affinity from embeddings when available so zero entries do
  # not falsely look bimodal.
  if sparse.issparse(affinity):
    if embeddings is not None:
      sub_emb = embeddings[sub_idx] if sub_idx is not None else embeddings
      aff = utils.compute_affinity_matrix(sub_emb)
    elif sub_idx is not None:
      aff = affinity[sub_idx][:, sub_idx].toarray()
    else:
      aff = affinity.toarray()
  elif sub_idx is not None:
    aff = affinity[np.ix_(sub_idx, sub_idx)]
  else:
    aff = affinity

  if (fallback_options.single_cluster_condition ==
      SingleClusterCondition.AllAffinity):
    if (aff.min() >
        fallback_options.single_cluster_affinity_threshold):
      return True
  elif (fallback_options.single_cluster_condition ==
        SingleClusterCondition.NeighborAffinity):
    neighbor_affinity = np.diag(aff, k=1)
    if (neighbor_affinity.min() >
        fallback_options.single_cluster_affinity_threshold):
      return True
  elif (fallback_options.single_cluster_condition ==
        SingleClusterCondition.AffinityStd):
    if (np.std(aff) <
        fallback_options.single_cluster_affinity_threshold):
      return True
  elif (fallback_options.single_cluster_condition ==
        SingleClusterCondition.AffinityGmmBic):
    # Compute upper triangular matrix values to exclude diagonal values.
    if (fallback_options.single_cluster_affinity_diagonal_offset >=
        aff.shape[0] - 1):
      raise ValueError(
          "single_cluster_affinity_diagonal_offset must be significantly "
          "smaller than affinity matrix dimension")
    upper_indices = np.triu_indices(
        aff.shape[0],
        fallback_options.single_cluster_affinity_diagonal_offset)
    affinity_values = np.expand_dims(aff[upper_indices], 1)
    if np.ptp(affinity_values) <= 1e-12:
      return True

    # Fit GMM and compare BIC.
    gmm1 = GaussianMixture(
        n_components=1, random_state=fallback_options.random_state)
    gmm2 = GaussianMixture(
        n_components=2, random_state=fallback_options.random_state)
    gmm1.fit(affinity_values)
    gmm2.fit(affinity_values)
    bic1 = gmm1.bic(affinity_values)
    bic2 = gmm2.bic(affinity_values)
    return bic1 < bic2
  else:
    raise TypeError("Unsupported single_cluster_condition")
  return False
