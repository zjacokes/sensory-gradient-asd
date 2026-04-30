"""
sensory_gradient.stability
==========================
Cross-validated cluster stability using split-half predictability.

This module implements the core stability metric used in the paper: a
split-half predictability design in which (1) clusters are learned on a
training set, (2) a KNN classifier bridges those labels to the test set,
(3) the test set is *independently* clustered, and (4) ARI is computed
between the bridged prediction and the independent solution.

It also implements two alternative extensions for comparison:

  - ``stability_ari_hungarian_refit`` : refit on every fold, align labels
    via the Hungarian algorithm, compute ARI between corresponding folds.
  - ``stability_ari_nystrom`` : Nyström kernel approximation to project
    test-set spectral coordinates into the training embedding, then cluster.

See ``docs/knn_extension.md`` for full methodological rationale and a
comparison of all three approaches.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.preprocessing import normalize
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh

from .config import (
    KNN_CLF_N_NEIGHBORS,
    KMEANS_N_INIT,
    N_SPLITS_STABILITY,
    RANDOM_STATE,
    SPEC_KNN,
    TEST_SIZE_STABILITY,
)


# ---------------------------------------------------------------------------
# Internal clustering helpers
# ---------------------------------------------------------------------------

def _kmeans(X: np.ndarray, k: int, seed: int | None) -> np.ndarray:
    """Fit KMeans on *X* and return integer labels."""
    return KMeans(n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT).fit_predict(X)


def _spectral_embed_and_cluster(
    X: np.ndarray, k: int, knn: int, seed: int | None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spectral embedding via sklearn SpectralEmbedding (normalized graph
    Laplacian, kNN affinity), then KMeans in embedding space.

    Returns
    -------
    labels : np.ndarray of int, shape (n,)
    X_spec : np.ndarray of float, shape (n, 2)
    """
    spec = SpectralEmbedding(
        n_components=2,
        affinity="nearest_neighbors",
        n_neighbors=knn,
        random_state=seed,
    )
    X_spec = spec.fit_transform(X)
    labels = KMeans(n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT).fit_predict(X_spec)
    return labels, X_spec


def _align_labels_hungarian(labels_a: np.ndarray, labels_b: np.ndarray, k: int) -> np.ndarray:
    """
    Permute *labels_b* so that its cluster indices best match *labels_a*,
    using the Hungarian algorithm on the confusion matrix.

    This is necessary when comparing two independent clusterings whose
    arbitrary integer labels may not correspond.
    """
    confusion = np.zeros((k, k), dtype=int)
    for a, b in zip(labels_a, labels_b):
        confusion[a, b] += 1
    row_ind, col_ind = linear_sum_assignment(-confusion)
    perm = np.zeros(k, dtype=int)
    for r, c in zip(row_ind, col_ind):
        perm[c] = r
    return perm[labels_b]


# ---------------------------------------------------------------------------
# Method 1 (paper): KNN classifier bridge (split-half predictability)
# ---------------------------------------------------------------------------

def stability_ari_knn_bridge(
    X: np.ndarray,
    method: str,
    k: int,
    knn: int = SPEC_KNN,
    n_splits: int = N_SPLITS_STABILITY,
    test_size: float = TEST_SIZE_STABILITY,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """
    Split-half predictability stability (method used in the paper).

    Design
    ------
    For each of *n_splits* random 80/20 train-test splits:

    1. Cluster the **training set**.
    2. For spectral: fit a KNN classifier on (X_train, labels_train) to
       learn a raw-feature → cluster-label mapping. Predict test-set labels
       from raw X_test. This bridges the transductive spectral embedding to
       unseen points without forcing them into the training coordinate system.
       For k-means: use KMeans.predict() directly (centroids are inductive).
    3. Independently cluster the **test set** from scratch.
    4. Compute ARI(independent_test_labels, predicted_test_labels).

    The question being asked: *if I had only the test set, would I arrive at
    the same cluster assignments that the training-set neighborhood structure
    predicts?* This is a stronger test than standard k-fold CV because both
    the reference and the comparison are computed independently.

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
        Standardized feature matrix.
    method : {'kmeans', 'spectral'}
    k : int
        Number of clusters.
    knn : int
        kNN parameter for spectral embedding.
    n_splits : int
        Number of ShuffleSplit resamples.
    test_size : float
        Proportion held out per resample (0.20 in the paper).
    seed : int
        Random state for ShuffleSplit.

    Returns
    -------
    mean_ari : float
    std_ari : float
    """
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    aris = []

    for train_idx, test_idx in splitter.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]

        if method == "kmeans":
            km = KMeans(n_clusters=k, random_state=None, n_init=KMEANS_N_INIT).fit(X_tr)
            lab_pred = km.predict(X_te)
            lab_te = _kmeans(X_te, k=k, seed=None)

        elif method == "spectral":
            lab_tr, _ = _spectral_embed_and_cluster(X_tr, k=k, knn=knn, seed=None)
            # Bridge: KNN classifier on raw feature space → cluster labels
            clf = KNeighborsClassifier(n_neighbors=KNN_CLF_N_NEIGHBORS).fit(X_tr, lab_tr)
            lab_pred = clf.predict(X_te)
            # Independent test-set clustering
            lab_te, _ = _spectral_embed_and_cluster(X_te, k=k, knn=knn, seed=None)

        else:
            raise ValueError(f"Unknown method: {method!r}. Use 'kmeans' or 'spectral'.")

        aris.append(adjusted_rand_score(lab_te, lab_pred))

    aris = np.array(aris)
    return float(np.mean(aris)), float(np.std(aris))


# ---------------------------------------------------------------------------
# Method 2 (comparison): Hungarian refit
# ---------------------------------------------------------------------------

def stability_ari_hungarian_refit(
    X: np.ndarray,
    method: str,
    k: int,
    knn: int = SPEC_KNN,
    n_splits: int = N_SPLITS_STABILITY,
    test_size: float = TEST_SIZE_STABILITY,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """
    Hungarian-aligned refit stability.

    Design
    ------
    For each split:

    1. Cluster the **full sample** → reference labels.
    2. Cluster the **training set** → train labels (different subjects).
    3. Cluster the **test set** independently → test labels.
    4. Align test labels to reference via Hungarian algorithm on the
       shared confusion matrix.
    5. Compute ARI(reference_test_subset, aligned_test_labels).

    Limitation
    ----------
    Because train and test contain different subjects, the label alignment
    step conflates initialization variance with genuine instability. The
    ARI here measures agreement between an independent test-set solution
    and the full-sample reference — which is informative but asks a
    different question from KNN-bridge (it is not a generalization test).

    Parameters
    ----------
    (same as stability_ari_knn_bridge)

    Returns
    -------
    mean_ari : float
    std_ari : float
    """
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    aris = []

    # Full-sample reference clustering (used for Hungarian alignment)
    if method == "kmeans":
        ref_labels = _kmeans(X, k=k, seed=RANDOM_STATE)
    else:
        ref_labels, _ = _spectral_embed_and_cluster(X, k=k, knn=knn, seed=RANDOM_STATE)

    for train_idx, test_idx in splitter.split(X):
        X_te = X[test_idx]
        ref_te = ref_labels[test_idx]

        if method == "kmeans":
            lab_te = _kmeans(X_te, k=k, seed=None)
        else:
            lab_te, _ = _spectral_embed_and_cluster(X_te, k=k, knn=knn, seed=None)

        # Align test labels to reference labels via Hungarian algorithm
        aligned = _align_labels_hungarian(ref_te, lab_te, k=k)
        aris.append(adjusted_rand_score(ref_te, aligned))

    aris = np.array(aris)
    return float(np.mean(aris)), float(np.std(aris))


# ---------------------------------------------------------------------------
# Method 3 (comparison): Nyström extension
# ---------------------------------------------------------------------------

def _nystrom_embed_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    knn: int,
    n_components: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Nyström approximation to project X_test into X_train's spectral
    embedding coordinate system.

    The Nyström method approximates the eigenvectors of the full graph
    Laplacian using only the training set, then extends them to test
    points via the out-of-sample kernel formula:

        phi_test = K_test_train @ phi_train @ Lambda^{-1}

    where phi_train are the training eigenvectors and Lambda are the
    corresponding eigenvalues.

    For a kNN affinity graph, the kernel is approximated as the
    row-normalized adjacency between test and train points (1 if test
    point j is among the k nearest training neighbors of test point i,
    0 otherwise). This is a standard approximation for discrete kNN graphs
    (see Bengio et al., 2004, NIPS).

    Returns
    -------
    X_train_embedded : np.ndarray, shape (n_train, n_components)
    X_test_embedded  : np.ndarray, shape (n_test, n_components)
    """
    from sklearn.metrics.pairwise import euclidean_distances

    # --- Training embedding via full Laplacian eigenvectors ---
    A_train = kneighbors_graph(
        X_train, n_neighbors=knn, mode="connectivity", include_self=False
    ).toarray()
    # Symmetrize
    A_sym = np.maximum(A_train, A_train.T).astype(float)
    D = np.diag(A_sym.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / (np.sqrt(A_sym.sum(axis=1)) + 1e-12))
    L_norm = np.eye(len(A_sym)) - D_inv_sqrt @ A_sym @ D_inv_sqrt

    # Smallest n_components + 1 eigenvectors (skip trivial zero)
    eigenvalues, eigenvectors = np.linalg.eigh(L_norm)
    idx = np.argsort(eigenvalues)[1 : n_components + 1]
    phi_train = eigenvectors[:, idx]       # shape (n_train, n_components)
    lambda_vals = eigenvalues[idx]         # shape (n_components,)

    # --- Nyström extension to test points ---
    # Approximate kernel: for each test point, find kNN in training set
    dists = euclidean_distances(X_test, X_train)
    nn_idx = np.argsort(dists, axis=1)[:, :knn]

    K_test_train = np.zeros((len(X_test), len(X_train)))
    for i, neighbors in enumerate(nn_idx):
        K_test_train[i, neighbors] = 1.0

    # Row-normalize (approximate stationary distribution)
    row_sums = K_test_train.sum(axis=1, keepdims=True) + 1e-12
    K_norm = K_test_train / row_sums

    phi_test = K_norm @ phi_train @ np.diag(1.0 / (lambda_vals + 1e-12))

    return phi_train, phi_test


def stability_ari_nystrom(
    X: np.ndarray,
    k: int,
    knn: int = SPEC_KNN,
    n_splits: int = N_SPLITS_STABILITY,
    test_size: float = TEST_SIZE_STABILITY,
    seed: int = RANDOM_STATE,
) -> Tuple[float, float]:
    """
    Nyström-extension stability for spectral clustering.

    Design
    ------
    For each split:

    1. Compute training spectral embedding via normalized graph Laplacian.
    2. Project test points into the *same* coordinate system using the
       Nyström approximation.
    3. Cluster train + projected test together via KMeans.
    4. Extract test-set labels from the combined clustering.
    5. Independently cluster the raw test set (sklearn SpectralEmbedding).
    6. Align labels via Hungarian algorithm and compute ARI.

    Limitation
    ----------
    Nyström forces test points into the training embedding's coordinate
    system, so it cannot answer the split-half predictability question
    (whether two independent solutions agree). It asks instead: *do test
    points land in the same regions as the training clusters?* This is
    sensitive to coordinate-system drift across training folds.

    Returns
    -------
    mean_ari : float
    std_ari : float
    """
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    aris = []

    for train_idx, test_idx in splitter.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]

        try:
            phi_tr, phi_te = _nystrom_embed_test(X_tr, X_te, knn=knn)
        except Exception:
            # Nyström can fail on degenerate splits (very small test sets);
            # skip and note in caller
            continue

        # KMeans on combined embedding
        X_combined = np.vstack([phi_tr, phi_te])
        labels_combined = _kmeans(X_combined, k=k, seed=None)
        lab_te_nystrom = labels_combined[len(X_tr):]

        # Independent test-set clustering for comparison
        lab_te_indep, _ = _spectral_embed_and_cluster(X_te, k=k, knn=knn, seed=None)

        # Align and score
        aligned = _align_labels_hungarian(lab_te_indep, lab_te_nystrom, k=k)
        aris.append(adjusted_rand_score(lab_te_indep, aligned))

    if not aris:
        return float("nan"), float("nan")

    aris = np.array(aris)
    return float(np.mean(aris)), float(np.std(aris))
