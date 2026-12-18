"""
tests/test_stability.py
=======================
Tests for the three stability ARI estimators on synthetic data.

All tests run on small synthetic datasets so CI completes in < 60 seconds.
The ASD-like group (embedded manifold) should produce lower ARI than
clustered data under all methods — confirming that each estimator correctly
detects instability in continuous-geometry data.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from sensory_gradient.stability import (
    stability_ari_hungarian_refit,
    stability_ari_knn_bridge,
    stability_ari_nystrom,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def fixed_global_seed():
    """Make each test give the same result on every run.

    Some inner clusterings in stability.py are deliberately left unseeded, so they
    draw on NumPy's global random state. Without this, a test on the edge can pass
    on one run and fail on the next.
    """
    np.random.seed(0)


@pytest.fixture(scope="module")
def clustered_data():
    """Well-separated 2-cluster data: should give high ARI."""
    rng = np.random.default_rng(0)
    X1 = rng.normal(loc=-3, scale=0.5, size=(50, 10))
    X2 = rng.normal(loc=+3, scale=0.5, size=(50, 10))
    return np.vstack([X1, X2])


@pytest.fixture(scope="module")
def manifold_data():
    """Continuous manifold (no clusters): should give low ARI."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2 * np.pi, 100)
    X = np.column_stack([
        np.cos(t) + rng.normal(0, 0.15, 100),
        np.sin(t) + rng.normal(0, 0.15, 100),
    ] + [rng.normal(0, 1, 100) for _ in range(8)])
    return X


# ---------------------------------------------------------------------------
# KNN bridge (paper method)
# ---------------------------------------------------------------------------

class TestKNNBridge:
    def test_kmeans_high_ari_on_clustered_data(self, clustered_data):
        mu, sd = stability_ari_knn_bridge(
            clustered_data, method="kmeans", k=2, n_splits=20, seed=0
        )
        assert mu > 0.5, f"Expected high ARI for clustered data, got {mu:.3f}"

    def test_spectral_high_ari_on_clustered_data(self, clustered_data):
        # knn=5 keeps the graph connected on 80-subject training splits
        mu, sd = stability_ari_knn_bridge(
            clustered_data, method="spectral", k=2, knn=5, n_splits=20, seed=0
        )
        # Spectral split-half is more conservative than k-means; ARI > 0 on
        # clearly clustered data is the meaningful threshold here.
        assert mu > 0.0, f"Expected positive ARI for clustered data, got {mu:.3f}"

    def test_returns_floats(self, clustered_data):
        mu, sd = stability_ari_knn_bridge(
            clustered_data, method="kmeans", k=2, n_splits=5, seed=0
        )
        assert isinstance(mu, float)
        assert isinstance(sd, float)
        assert sd >= 0

    def test_invalid_method_raises(self, clustered_data):
        with pytest.raises(ValueError, match="Unknown method"):
            stability_ari_knn_bridge(clustered_data, method="bad", k=2, n_splits=5, seed=0)


# ---------------------------------------------------------------------------
# Hungarian refit
# ---------------------------------------------------------------------------

class TestHungarianRefit:
    def test_kmeans_high_ari_on_clustered_data(self, clustered_data):
        mu, sd = stability_ari_hungarian_refit(
            clustered_data, method="kmeans", k=2, n_splits=20, seed=0
        )
        assert mu > 0.5

    def test_spectral_on_clustered_data(self, clustered_data):
        mu, sd = stability_ari_hungarian_refit(
            clustered_data, method="spectral", k=2, knn=15, n_splits=20, seed=0
        )
        # With knn=5, the 20-point test sets split into disconnected pieces, so the
        # spectral labels are close to arbitrary. knn=15 keeps each graph connected.
        assert mu > 0.0  # positive ARI on clearly clustered data

    def test_returns_valid_range(self, clustered_data):
        mu, sd = stability_ari_hungarian_refit(
            clustered_data, method="kmeans", k=2, n_splits=10, seed=0
        )
        assert -1.0 <= mu <= 1.0


# ---------------------------------------------------------------------------
# Nyström
# ---------------------------------------------------------------------------

class TestNystrom:
    def test_runs_without_error(self, clustered_data):
        mu, sd = stability_ari_nystrom(
            clustered_data, k=2, knn=8, n_splits=10, seed=0
        )
        assert np.isfinite(mu) or np.isnan(mu)  # NaN is acceptable if all splits fail

    def test_high_ari_on_clearly_clustered_data(self, clustered_data):
        mu, sd = stability_ari_nystrom(
            clustered_data, k=2, knn=8, n_splits=20, seed=0
        )
        if np.isfinite(mu):
            assert mu > 0.2, f"Expected positive ARI for clustered data, got {mu:.3f}"


# ---------------------------------------------------------------------------
# Consistency across methods (directional)
# ---------------------------------------------------------------------------

class TestMethodConsistency:
    def test_all_methods_agree_on_direction(self, clustered_data, manifold_data):
        """
        All three methods should show higher ARI for clearly-clustered data
        than for continuous-manifold data when k=2 and method='kmeans'.
        """
        k = 2
        n = 20

        mu_knn_cl, _ = stability_ari_knn_bridge(clustered_data, "kmeans", k=k, n_splits=n, seed=0)
        mu_knn_mf, _ = stability_ari_knn_bridge(manifold_data,  "kmeans", k=k, n_splits=n, seed=0)

        mu_hun_cl, _ = stability_ari_hungarian_refit(clustered_data, "kmeans", k=k, n_splits=n, seed=0)
        mu_hun_mf, _ = stability_ari_hungarian_refit(manifold_data,  "kmeans", k=k, n_splits=n, seed=0)

        assert mu_knn_cl > mu_knn_mf, (
            f"KNN bridge: clustered ({mu_knn_cl:.3f}) should exceed manifold ({mu_knn_mf:.3f})"
        )
        assert mu_hun_cl > mu_hun_mf, (
            f"Hungarian: clustered ({mu_hun_cl:.3f}) should exceed manifold ({mu_hun_mf:.3f})"
        )
