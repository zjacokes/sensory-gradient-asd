"""
sensory_gradient.kmeans_clustering
===================================
k-means clustering pipeline (Algorithm 6 in the paper).

Implements the full k-sweep: for each candidate k, clustering metrics
(silhouette, Calinski-Harabasz, Davies-Bouldin) and stability ARI are
computed, and the optimal k is selected by silhouette score subject to
a minimum-cluster-fraction constraint.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from .config import (
    K_MAX,
    K_MIN,
    KMEANS_N_INIT,
    MIN_CLUSTER_FRACTION,
    N_SPLITS_STABILITY,
    RANDOM_STATE,
    SPEC_KNN,
    TEST_SIZE_STABILITY,
)
from .stability import stability_ari_knn_bridge


# ---------------------------------------------------------------------------
# Cluster quality metrics
# ---------------------------------------------------------------------------

def cluster_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Compute standard cluster quality metrics in the space where clustering
    was defined (raw feature space for k-means; spectral embedding space
    for spectral clustering).

    Parameters
    ----------
    X : np.ndarray
        The coordinate space in which to evaluate cluster quality.
    labels : np.ndarray of int

    Returns
    -------
    dict with keys: silhouette, calinski_harabasz, davies_bouldin,
                    n_clusters, min_cluster_n, max_cluster_n,
                    min_cluster_frac, median_cluster_n
    """
    n_unique = len(np.unique(labels))
    out: Dict[str, float] = {}

    if n_unique > 1:
        out["silhouette"]         = float(silhouette_score(X, labels))
        out["calinski_harabasz"]  = float(calinski_harabasz_score(X, labels))
        out["davies_bouldin"]     = float(davies_bouldin_score(X, labels))
    else:
        out["silhouette"]        = float("nan")
        out["calinski_harabasz"] = float("nan")
        out["davies_bouldin"]    = float("nan")

    counts = pd.Series(labels).value_counts().sort_index()
    out["n_clusters"]       = int(len(counts))
    out["min_cluster_n"]    = int(counts.min())
    out["max_cluster_n"]    = int(counts.max())
    out["min_cluster_frac"] = float(counts.min() / len(labels))
    out["median_cluster_n"] = float(counts.median())
    return out


# ---------------------------------------------------------------------------
# k selection
# ---------------------------------------------------------------------------

def choose_k(
    df_k: pd.DataFrame,
    min_cluster_frac: float = MIN_CLUSTER_FRACTION,
) -> Dict[str, Optional[int]]:
    """
    Select the optimal k from a k-sweep table.

    Selection criterion (Algorithm 6, step 4):
      1. Exclude any k where the smallest cluster contains < 7% of n.
         This prevents trivially small or degenerate clusters from being
         reported as stable solutions.
      2. Among feasible solutions, select k = argmax(silhouette score).
      3. Ties are broken by stability ARI (mean across resamples).

    Parameters
    ----------
    df_k : pd.DataFrame
        Output of ``evaluate_k_sweep``.
    min_cluster_frac : float
        Minimum acceptable smallest-cluster fraction (default: 0.07).

    Returns
    -------
    dict with keys: selected_k (int or None), reason (str)
    """
    feasible = df_k[df_k["min_cluster_frac_mean"] >= min_cluster_frac].copy()
    if feasible.empty:
        return {"selected_k": None, "reason": "No k satisfies the minimum cluster fraction threshold."}

    feasible = feasible.sort_values(
        ["silhouette_mean", "stability_ari_mean"], ascending=False
    )
    k_sel = int(feasible.iloc[0]["k"])
    return {"selected_k": k_sel, "reason": "Maximum silhouette score among feasible solutions."}


# ---------------------------------------------------------------------------
# k sweep
# ---------------------------------------------------------------------------

def evaluate_k_sweep(
    X: np.ndarray,
    method: str,
    knn: int = SPEC_KNN,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    n_splits: int = N_SPLITS_STABILITY,
    test_size: float = TEST_SIZE_STABILITY,
    seed: int = RANDOM_STATE,
    stability_method: str = "knn_bridge",
) -> pd.DataFrame:
    """
    For each k in [k_min, k_max]:

    - Fit the clustering method on the full standardized matrix.
    - Compute cluster quality metrics in the appropriate space.
    - Compute stability ARI (mean ± SD across *n_splits* resamples).

    For spectral clustering, quality metrics are computed in the
    2-dimensional spectral embedding space (consistent with where the
    clusters are actually defined). For k-means, metrics are computed
    in the raw standardized feature space.

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
        Standardized feature matrix.
    method : {'kmeans', 'spectral'}
    knn : int
        kNN for spectral embedding.
    stability_method : {'knn_bridge', 'hungarian_refit', 'nystrom'}
        Which stability ARI estimator to use (default: 'knn_bridge',
        the method used in the paper).

    Returns
    -------
    pd.DataFrame with one row per k.
    """
    from .stability import stability_ari_hungarian_refit, stability_ari_nystrom

    rows = []
    for k in range(k_min, k_max + 1):
        if method == "kmeans":
            labels = KMeans(
                n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT
            ).fit_predict(X)
            metrics = cluster_metrics(X, labels)
        else:
            from .spectral_embedding import compute_spectral_embedding
            from sklearn.cluster import KMeans as _KM
            X_spec = compute_spectral_embedding(X, knn=knn, random_state=seed)
            labels = _KM(n_clusters=k, random_state=seed, n_init=KMEANS_N_INIT).fit_predict(X_spec)
            metrics = cluster_metrics(X_spec, labels)

        # Stability ARI
        if stability_method == "knn_bridge":
            stab_mu, stab_sd = stability_ari_knn_bridge(
                X, method=method, k=k, knn=knn,
                n_splits=n_splits, test_size=test_size, seed=seed,
            )
        elif stability_method == "hungarian_refit":
            stab_mu, stab_sd = stability_ari_hungarian_refit(
                X, method=method, k=k, knn=knn,
                n_splits=n_splits, test_size=test_size, seed=seed,
            )
        elif stability_method == "nystrom":
            if method != "spectral":
                raise ValueError("Nyström stability is only defined for spectral clustering.")
            stab_mu, stab_sd = stability_ari_nystrom(
                X, k=k, knn=knn,
                n_splits=n_splits, test_size=test_size, seed=seed,
            )
        else:
            raise ValueError(f"Unknown stability_method: {stability_method!r}")

        rows.append({
            "k":                    k,
            "silhouette_mean":      metrics["silhouette"],
            "calinski_harabasz":    metrics["calinski_harabasz"],
            "davies_bouldin":       metrics["davies_bouldin"],
            "min_cluster_frac_mean": metrics["min_cluster_frac"],
            "min_cluster_n":        metrics["min_cluster_n"],
            "max_cluster_n":        metrics["max_cluster_n"],
            "stability_ari_mean":   stab_mu,
            "stability_ari_sd":     stab_sd,
        })

    return pd.DataFrame(rows)
