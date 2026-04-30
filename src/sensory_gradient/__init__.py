"""
sensory-gradient-asd
====================
Python package for the sensory gradient analysis pipeline described in:

    "Autism Sensory Profiles Predict Stimulus-Evoked Insula Connectivity"
    (medRxiv, 2026) — https://doi.org/10.64898/2026.04.29.26352062

Sub-modules
-----------
config              Central parameters (Q_MAP, k-sweep range, etc.)
preprocessing       Data loading, imputation, quadrant scoring, standardization
spectral_embedding  Spectral embedding, kNN sensitivity, perturbation stability
kmeans_clustering   k-means pipeline: k-sweep, metrics, k selection
stability           Cluster stability: KNN bridge, Hungarian refit, Nyström
feature_importance  Spearman ρ on Eig1, bootstrap CIs, loading mass
lmer_export         Build 3dLMEr dataTable TSV
"""

from .config import (  # noqa: F401
    K_MAX,
    K_MIN,
    MIN_CLUSTER_FRACTION,
    N_SPLITS_STABILITY,
    Q_MAP,
    RANDOM_STATE,
    SENSORY_VARS,
    SPEC_KNN,
    SPEC_KNN_GRID,
    TEST_SIZE_STABILITY,
)

__version__ = "0.1.0"
