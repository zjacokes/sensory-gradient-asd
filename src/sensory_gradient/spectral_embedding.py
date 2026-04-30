"""
sensory_gradient.spectral_embedding
=====================================
Spectral embedding, kNN sensitivity analysis, and perturbation-bootstrap
stability of the first eigenvector.

The primary output of this module is the first spectral eigenvector
(``Item_Spec1``), which serves as the continuous sensory severity score
in downstream voxel-wise neuroimaging analyses.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.manifold import SpectralEmbedding
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh

from .config import (
    RANDOM_STATE,
    SPEC_KNN,
    SPEC_KNN_GRID,
    SPEC_N_COMPONENTS,
)


# ---------------------------------------------------------------------------
# Sign alignment
# ---------------------------------------------------------------------------

def align_sign(vec: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    Flip the sign of *vec* if its Pearson correlation with *ref* is negative.

    Eigenvectors are sign-indeterminate; we align Eig1 so that higher values
    correspond to higher total sensory scores (positive correlation with
    ``Total_Sensory_SumQuads``).
    """
    r = np.corrcoef(vec, ref)[0, 1]
    return vec if (np.isfinite(r) and r >= 0.0) else -vec


# ---------------------------------------------------------------------------
# Core embedding
# ---------------------------------------------------------------------------

def compute_spectral_embedding(
    X: np.ndarray,
    knn: int = SPEC_KNN,
    n_components: int = SPEC_N_COMPONENTS,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """
    Compute a 2-dimensional spectral embedding of *X*.

    The normalized graph Laplacian is built from a symmetric kNN connectivity
    graph (binary adjacency, ``include_self=False``). The two eigenvectors
    corresponding to the smallest non-zero eigenvalues are returned.

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
        Standardized feature matrix.
    knn : int
        Number of nearest neighbors for graph construction.
    n_components : int
        Number of embedding dimensions (2 in the paper).
    random_state : int

    Returns
    -------
    X_spec : np.ndarray, shape (n, n_components)
        Columns are the embedding dimensions (Eig1, Eig2, …).
    """
    spec = SpectralEmbedding(
        n_components=n_components,
        affinity="nearest_neighbors",
        n_neighbors=knn,
        random_state=random_state,
    )
    return spec.fit_transform(X)


def compute_laplacian_eigenvalues(
    X: np.ndarray,
    knn: int = SPEC_KNN,
    k_eigs: int = 15,
) -> np.ndarray:
    """
    Compute the smallest *k_eigs* eigenvalues of the normalized graph
    Laplacian for a spectral scree plot.

    Smooth eigenvalue growth (no large gap) indicates continuous manifold
    structure. A large gap after eigenvalue j would indicate j discrete
    subtypes.
    """
    adj = kneighbors_graph(X, n_neighbors=knn, mode="connectivity", include_self=True)
    L = laplacian(adj, normed=True)
    evals, _ = eigsh(L, k=min(k_eigs, X.shape[0] - 2), which="SM")
    return np.sort(evals)


# ---------------------------------------------------------------------------
# KNN sensitivity (kNN-grid robustness sweep)
# ---------------------------------------------------------------------------

def knn_sensitivity(
    X: np.ndarray,
    knn_grid: List[int] = SPEC_KNN_GRID,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Evaluate robustness of Eig1 across a range of kNN values.

    For each kNN in *knn_grid*, the first eigenvector is computed and its
    Pearson correlation with the reference embedding (kNN = 10, the middle
    of the grid) is recorded.

    High correlations (Table 3 in the paper: all > 0.95 for ASD,
    > 0.95 for Control across k ∈ {5, 8, 10, 12, 15}) indicate that the
    manifold geometry is not an artifact of a particular graph construction.

    Parameters
    ----------
    X : np.ndarray
    knn_grid : list of int
    random_state : int

    Returns
    -------
    pd.DataFrame with columns: knn, corr_with_ref, ref_knn
    """
    ref_knn = knn_grid[len(knn_grid) // 2]  # middle value = 10
    spec_ref = SpectralEmbedding(
        n_components=2,
        affinity="nearest_neighbors",
        n_neighbors=ref_knn,
        random_state=random_state,
    )
    E_ref = spec_ref.fit_transform(X)[:, 0]

    rows = []
    for k in knn_grid:
        spec = SpectralEmbedding(
            n_components=2,
            affinity="nearest_neighbors",
            n_neighbors=k,
            random_state=random_state,
        )
        E = spec.fit_transform(X)[:, 0]
        E = align_sign(E, E_ref)
        r = float(np.corrcoef(E, E_ref)[0, 1])
        rows.append({"knn": k, "corr_with_ref": r, "ref_knn": ref_knn})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Perturbation-bootstrap stability of Eig1
# ---------------------------------------------------------------------------

def embedding_perturbation_stability(
    X: np.ndarray,
    knn: int = SPEC_KNN,
    n_boot: int = 200,
    seed: int = RANDOM_STATE,
) -> Dict[str, float]:
    """
    Assess stability of Eig1 via bootstrap perturbation.

    On each bootstrap resample (sampling n subjects with replacement),
    the spectral embedding is recomputed and Eig1 is correlated with the
    baseline Eig1 at the resampled indices (after sign alignment).

    A high mean correlation (e.g., > 0.95) across resamples indicates that
    the latent dimension is not sensitive to the precise set of subjects
    used to build the graph.

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
    knn : int
    n_boot : int
        Number of bootstrap resamples.
    seed : int

    Returns
    -------
    dict with keys: eig1_boot_corr_mean, _sd, _p05, _p50, _p95, knn, n_boot
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]

    base_spec = SpectralEmbedding(
        n_components=2,
        affinity="nearest_neighbors",
        n_neighbors=knn,
        random_state=RANDOM_STATE,
    )
    base_E = base_spec.fit_transform(X)[:, 0]

    corrs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        Xb = X[idx]
        spec_b = SpectralEmbedding(
            n_components=2,
            affinity="nearest_neighbors",
            n_neighbors=knn,
            random_state=None,
        )
        Eb = spec_b.fit_transform(Xb)[:, 0]
        Eb = align_sign(Eb, base_E[idx])
        r = np.corrcoef(Eb, base_E[idx])[0, 1]
        corrs.append(r)

    corrs = np.array(corrs)
    return {
        "eig1_boot_corr_mean": float(np.nanmean(corrs)),
        "eig1_boot_corr_sd":   float(np.nanstd(corrs)),
        "eig1_boot_corr_p05":  float(np.nanpercentile(corrs, 5)),
        "eig1_boot_corr_p50":  float(np.nanpercentile(corrs, 50)),
        "eig1_boot_corr_p95":  float(np.nanpercentile(corrs, 95)),
        "knn":    knn,
        "n_boot": n_boot,
    }
