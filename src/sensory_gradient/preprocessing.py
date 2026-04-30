"""
sensory_gradient.preprocessing
===============================
Data loading, imputation, quadrant scoring, and standardization.

All functions operate on pandas DataFrames and return either DataFrames
or numpy arrays, with no side effects on the input.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler

from .config import (
    Q_MAP,
    SENSORY_VARS,
    GROUP_COL,
    ID_VAR,
    RANDOM_STATE,
)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sensory_csv(path: str) -> pd.DataFrame:
    """
    Load a Sensory Profile CSV. Coerces all 60 item columns to numeric.

    Parameters
    ----------
    path : str
        Path to CSV file with columns ``sensory_a_1`` through ``sensory_a_60``
        and a ``group`` column encoding diagnostic status.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(path, low_memory=False)
    df[SENSORY_VARS] = df[SENSORY_VARS].apply(pd.to_numeric, errors="coerce")
    return df


def subset_group(df: pd.DataFrame, group_value: int) -> pd.DataFrame:
    """
    Return rows matching *group_value* in the ``group`` column.

    Parameters
    ----------
    df : pd.DataFrame
    group_value : int
        1 = ASD, 2 = Sibling, 3 = Control (see config.GROUP_*)
    """
    return df[df[GROUP_COL] == group_value].copy()


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

def impute_items(
    df: pd.DataFrame,
    item_cols: List[str] = SENSORY_VARS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Impute missing Sensory Profile items using Multivariate Imputation by
    Chained Equations (MICE) with a Random Forest estimator.

    In the original analysis, ordinal missingness was treated as Missing at
    Random (MAR). The Random Forest estimator handles the ordinal, non-linear
    structure of Sensory Profile items better than linear regression.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns in *item_cols*.
    item_cols : list of str
        Columns to impute (default: all 60 Sensory Profile items).
    random_state : int

    Returns
    -------
    pd.DataFrame
        Copy of *df* with imputed values in *item_cols*.
    """
    n_missing = df[item_cols].isna().sum().sum()
    if n_missing == 0:
        return df.copy()

    imp = IterativeImputer(
        estimator=RandomForestRegressor(n_jobs=-1, random_state=random_state),
        random_state=random_state,
    )
    df = df.copy()
    arr = imp.fit_transform(df[item_cols])
    df[item_cols] = pd.DataFrame(arr, columns=item_cols, index=df.index)
    return df


# ---------------------------------------------------------------------------
# Quadrant scoring
# ---------------------------------------------------------------------------

def add_quadrants(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Compute the four Sensory Profile quadrant totals and an overall sum.

    Quadrant scores are the sum of the 15 items in each quadrant.

    Returns
    -------
    df : pd.DataFrame
        Input DataFrame augmented with ``Quad_LowReg``, ``Quad_Seeking``,
        ``Quad_Sensitivity``, ``Quad_Avoiding``, and
        ``Total_Sensory_SumQuads``.
    quad_cols : list of str
        Names of the four new quadrant columns.
    """
    df = df.copy()
    quad_cols = []
    for q_name, items in Q_MAP.items():
        present = [c for c in items if c in df.columns]
        col = f"Quad_{q_name}"
        df[col] = df[present].sum(axis=1)
        quad_cols.append(col)
    df["Total_Sensory_SumQuads"] = df[quad_cols].sum(axis=1)
    return df, quad_cols


# ---------------------------------------------------------------------------
# Standardization
# ---------------------------------------------------------------------------

def standardize_matrix(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """
    Z-score standardize selected columns.

    Each feature is shifted to zero mean and unit variance prior to kNN
    graph construction. This ensures that items with wider response
    distributions (e.g., items with high inter-individual variance) do
    not dominate the graph-building distance metric.

    Parameters
    ----------
    df : pd.DataFrame
    cols : list of str

    Returns
    -------
    np.ndarray of shape (n_subjects, len(cols))
    """
    scaler = StandardScaler()
    return scaler.fit_transform(df[cols].values)
