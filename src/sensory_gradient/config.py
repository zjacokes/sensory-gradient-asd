"""
sensory_gradient.config
=======================
Central configuration for the sensory-gradient-asd pipeline.

All hard-coded parameters that appear in the methods section of the paper
are defined here with their exact values and citations. If you adapt this
pipeline to a different sensory questionnaire or cohort, this is the only
file you need to change.
"""

# ---------------------------------------------------------------------------
# Sensory Profile item inventory (items 1–60)
# Column names follow the convention: sensory_a_<item_number>
# ---------------------------------------------------------------------------
SENSORY_VARS = [f"sensory_a_{i}" for i in range(1, 61)]

# ---------------------------------------------------------------------------
# Quadrant membership map — Dunn (2007) four-quadrant framework.
# Each item is assigned to exactly one quadrant.
#   LowReg      : Low Registration   (Q1)
#   Seeking     : Sensation Seeking   (Q2)
#   Sensitivity : Sensory Sensitivity (Q3)
#   Avoiding    : Sensation Avoiding  (Q4)
# ---------------------------------------------------------------------------
Q_MAP = {
    "LowReg": [
        "sensory_a_3",  "sensory_a_6",  "sensory_a_12", "sensory_a_15",
        "sensory_a_21", "sensory_a_23", "sensory_a_36", "sensory_a_37",
        "sensory_a_39", "sensory_a_41", "sensory_a_44", "sensory_a_45",
        "sensory_a_52", "sensory_a_55", "sensory_a_59",
    ],
    "Seeking": [
        "sensory_a_2",  "sensory_a_4",  "sensory_a_8",  "sensory_a_10",
        "sensory_a_14", "sensory_a_17", "sensory_a_19", "sensory_a_28",
        "sensory_a_30", "sensory_a_32", "sensory_a_40", "sensory_a_42",
        "sensory_a_47", "sensory_a_50", "sensory_a_58",
    ],
    "Sensitivity": [
        "sensory_a_7",  "sensory_a_9",  "sensory_a_13", "sensory_a_16",
        "sensory_a_20", "sensory_a_22", "sensory_a_25", "sensory_a_27",
        "sensory_a_31", "sensory_a_33", "sensory_a_34", "sensory_a_48",
        "sensory_a_51", "sensory_a_54", "sensory_a_60",
    ],
    "Avoiding": [
        "sensory_a_1",  "sensory_a_5",  "sensory_a_11", "sensory_a_18",
        "sensory_a_24", "sensory_a_26", "sensory_a_29", "sensory_a_35",
        "sensory_a_38", "sensory_a_43", "sensory_a_46", "sensory_a_49",
        "sensory_a_53", "sensory_a_56", "sensory_a_57",
    ],
}

QUAD_PRETTY = {
    "Quad_LowReg":      "Low Registration",
    "Quad_Seeking":     "Sensation Seeking",
    "Quad_Sensitivity": "Sensory Sensitivity",
    "Quad_Avoiding":    "Sensation Avoiding",
}

# ---------------------------------------------------------------------------
# Group codes (as encoded in the source phenotypic CSV)
# ---------------------------------------------------------------------------
GROUP_ASD     = 1
GROUP_SIB     = 2
GROUP_CONTROL = 3

# ---------------------------------------------------------------------------
# Analysis parameters — values used in the published analysis.
# ---------------------------------------------------------------------------

# k-means / spectral k-sweep range
K_MIN = 2
K_MAX = 8

# Minimum cluster fraction: the smallest cluster must contain >= 7% of n.
# Solutions violating this threshold are excluded from k-selection.
MIN_CLUSTER_FRACTION = 0.07

# Stability cross-validation
N_SPLITS_STABILITY  = 100   # number of ShuffleSplit resamples
TEST_SIZE_STABILITY = 0.20  # held-out fraction per resample (20%)

# KNN classifier for spectral test-set label extension
# (see docs/knn_extension.md for full rationale)
KNN_CLF_N_NEIGHBORS = 5

# Spectral embedding
SPEC_N_COMPONENTS = 2
SPEC_KNN          = 10            # reference kNN value
SPEC_KNN_GRID     = [5, 8, 10, 12, 15]  # robustness sweep

# KMeans
KMEANS_N_INIT = 20  # n_init to reduce sensitivity to random initialization

# Feature importance
N_BOOT_LOADINGS = 200   # bootstrap resamples for Spearman CI
BOOT_SEED       = 123

# Global random state
RANDOM_STATE = 42

# Column name conventions
ID_VAR    = "record_number"
GROUP_COL = "group"
AGE_COL   = "interview_age_sensory_adol"
SEX_COL   = "sex"
