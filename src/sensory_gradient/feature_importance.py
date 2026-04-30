"""
sensory_gradient.feature_importance
=====================================
Spearman rank correlation between each Sensory Profile item and the
first spectral eigenvector (Eig1), with bootstrap confidence intervals.

Feature importance quantifies the degree of monotonic alignment between
an observed sensory item and the dominant latent sensory axis. Items with
higher |ρ| contribute more strongly to placing individuals along the
severity gradient.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import BOOT_SEED, N_BOOT_LOADINGS, Q_MAP, SENSORY_VARS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _item_quadrant_map() -> Dict[str, str]:
    """Return a dict mapping each item column name to its quadrant label."""
    m = {}
    for q, items in Q_MAP.items():
        for it in items:
            m[it] = q
    return m


def bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = N_BOOT_LOADINGS,
    seed: int = BOOT_SEED,
) -> Tuple[float, float]:
    """
    Compute a bootstrap 95% CI for Spearman's ρ between *x* and *y*.

    Parameters
    ----------
    x, y : np.ndarray
    n_boot : int
        Number of bootstrap resamples (200 in the paper).
    seed : int

    Returns
    -------
    ci_lo, ci_hi : float
        2.5th and 97.5th percentiles of the bootstrap distribution.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = spearmanr(x[idx], y[idx])
        rs.append(r)
    rs_arr = np.array(rs, dtype=float)
    lo, hi = float(np.nanpercentile(rs_arr, 2.5)), float(np.nanpercentile(rs_arr, 97.5))
    return lo, hi


# ---------------------------------------------------------------------------
# Main table
# ---------------------------------------------------------------------------

def feature_importance_table(
    df: pd.DataFrame,
    eig_col: str = "Item_Spec1",
    item_cols: List[str] = SENSORY_VARS,
    group_name: str = "",
    n_boot: int = N_BOOT_LOADINGS,
    seed: int = BOOT_SEED,
) -> pd.DataFrame:
    """
    Compute Spearman ρ between each item and Eig1, with bootstrap CI.

    Output is sorted by |ρ| (descending), annotated with quadrant
    membership and cumulative loading mass.

    Cumulative loading mass is the proportion of the total |ρ| sum
    accounted for by the top-N items. In the paper (ASD group), the
    top 15 items account for 43.9% of total loading mass.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain *eig_col* and all columns in *item_cols*.
    eig_col : str
        Column holding Eig1 values (e.g., ``'Item_Spec1'``).
    item_cols : list of str
    group_name : str
        Label for the group (used in the 'group' column).
    n_boot : int
    seed : int

    Returns
    -------
    pd.DataFrame with columns:
        group, item, quadrant, spearman_r, abs_r,
        ci2p5, ci97p5, loading_mass_pct, cum_loading_mass_pct,
        quadrant_mass_pct
    """
    qmap = _item_quadrant_map()
    x_eig = df[eig_col].values
    rows = []

    for col in item_cols:
        r, _ = spearmanr(df[col].values, x_eig)
        lo, hi = bootstrap_spearman_ci(df[col].values, x_eig, n_boot=n_boot, seed=seed)
        rows.append({
            "group":      group_name,
            "item":       col,
            "quadrant":   qmap.get(col, "NA"),
            "spearman_r": float(r),
            "abs_r":      float(abs(r)),
            "ci2p5":      lo,
            "ci97p5":     hi,
        })

    out = (
        pd.DataFrame(rows)
        .sort_values("abs_r", ascending=False)
        .reset_index(drop=True)
    )

    # Loading mass
    total_mass = out["abs_r"].sum() + 1e-12
    out["loading_mass_pct"] = 100.0 * out["abs_r"] / total_mass
    out["cum_loading_mass_pct"] = out["loading_mass_pct"].cumsum()

    # Per-quadrant mass summary merged back
    quad_mass = (
        out.groupby("quadrant")["loading_mass_pct"]
        .sum()
        .reset_index()
        .rename(columns={"loading_mass_pct": "quadrant_mass_pct"})
    )
    out = out.merge(quad_mass, on="quadrant", how="left")

    return out


def loading_mass_summary(
    imp: pd.DataFrame,
    cuts: Tuple[int, ...] = (5, 10, 15, 20, 30, 60),
) -> pd.DataFrame:
    """
    Return a compact table of cumulative loading mass at specified top-N cuts.

    Parameters
    ----------
    imp : pd.DataFrame
        Output of ``feature_importance_table``.
    cuts : tuple of int

    Returns
    -------
    pd.DataFrame with columns: top_n, cum_loading_mass_pct
    """
    rows = []
    for x in cuts:
        x = min(int(x), len(imp))
        rows.append({
            "top_n": x,
            "cum_loading_mass_pct": float(imp.loc[x - 1, "cum_loading_mass_pct"]),
        })
    return pd.DataFrame(rows)
