"""
Clustering module.

Groups face embeddings belonging to the same identity using Agglomerative
Hierarchical Clustering over cosine distance.

Improvements:
- Better handling of very small datasets.
- Complete linkage (less fragmentation than average linkage).
- Embedding normalization before clustering.
- More reliable confidence estimation.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances


@dataclass
class ClusterResult:
    labels: np.ndarray
    confidences: np.ndarray
    eps_used: float


def normalize_embeddings(embeddings):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return embeddings / norms


def cosine_distance_matrix(embeddings):
    return pairwise_distances(embeddings, metric="cosine")


def cosine_similarity(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def estimate_threshold(distance_matrix):
    """
    Automatically estimate clustering threshold.

    For very small datasets, use a stable threshold instead of relying on
    pairwise-gap estimation, which is unreliable when only a few images are
    available.

    For larger datasets, use the largest-gap heuristic.
    """

    n = distance_matrix.shape[0]

    # Small datasets (typical assignment/demo case)
    if n <= 20:
        return 0.75

    iu = np.triu_indices(n, k=1)
    pairwise = np.sort(distance_matrix[iu])

    if len(pairwise) < 2:
        return 0.75

    gaps = np.diff(pairwise)
    idx = np.argmax(gaps)

    threshold = (pairwise[idx] + pairwise[idx + 1]) / 2

    threshold = float(np.clip(threshold, 0.55, 0.85))

    return threshold


def cluster_faces(embeddings, eps=None, min_samples=2):

    embeddings = normalize_embeddings(embeddings)

    dmat = cosine_distance_matrix(embeddings)

    if eps is None:
        eps = estimate_threshold(dmat)

    print(f"\nUsing clustering threshold: {eps:.3f}")

    print("\nCosine Distance Matrix:")
    print(np.round(dmat, 3))

    if len(embeddings) == 1:
        labels = np.array([0])

    else:

        model = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            distance_threshold=eps,
        )

        labels = model.fit_predict(dmat)

    confidences = compute_confidences(embeddings, labels)

    return ClusterResult(
        labels=labels,
        confidences=confidences,
        eps_used=eps,
    )


def compute_confidences(embeddings, labels):

    confidences = np.zeros(len(labels))

    unique = np.unique(labels)

    for i in range(len(labels)):

        cluster = labels[i]

        idx = np.where(labels == cluster)[0]

        # Singleton cluster
        if len(idx) == 1:
            confidences[i] = 60.0
            continue

        cluster_embeddings = embeddings[idx]

        similarities = []

        for emb in cluster_embeddings:

            if np.array_equal(embeddings[i], emb):
                continue

            similarities.append(
                cosine_similarity(embeddings[i], emb)
            )

        own_similarity = np.mean(similarities)

        other_best = -1

        for other_cluster in unique:

            if other_cluster == cluster:
                continue

            other_idx = np.where(labels == other_cluster)[0]

            other_embeddings = embeddings[other_idx]

            sim = np.mean([
                cosine_similarity(embeddings[i], e)
                for e in other_embeddings
            ])

            other_best = max(other_best, sim)

        margin = own_similarity - other_best

        confidence = (
            0.7 * own_similarity +
            0.3 * np.clip(margin, 0, 1)
        )

        confidence = np.clip(confidence, 0, 1)

        confidences[i] = confidence * 100

    return confidences