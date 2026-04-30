"""tests/test_preprocessing.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest
from sensory_gradient.preprocessing import add_quadrants, impute_items, standardize_matrix
from sensory_gradient.config import SENSORY_VARS, Q_MAP


def _make_df(n=20, seed=0):
    rng = np.random.default_rng(seed)
    data = {col: rng.integers(1, 6, size=n) for col in SENSORY_VARS}
    data["group"] = 1
    return pd.DataFrame(data)


def test_add_quadrants_columns():
    df = _make_df()
    out, quad_cols = add_quadrants(df)
    assert len(quad_cols) == 4
    for q in quad_cols:
        assert q in out.columns
    assert "Total_Sensory_SumQuads" in out.columns


def test_add_quadrants_sum_correct():
    df = _make_df()
    out, quad_cols = add_quadrants(df)
    recomputed = out[quad_cols].sum(axis=1)
    pd.testing.assert_series_equal(
        recomputed.reset_index(drop=True),
        out["Total_Sensory_SumQuads"].reset_index(drop=True),
        check_names=False,
    )


def test_impute_no_missing():
    df = _make_df()
    out = impute_items(df)
    assert out[SENSORY_VARS].isna().sum().sum() == 0


def test_impute_fills_missing():
    df = _make_df()
    df.loc[0, "sensory_a_1"] = np.nan
    df.loc[5, "sensory_a_30"] = np.nan
    out = impute_items(df)
    assert not out["sensory_a_1"].isna().any()
    assert not out["sensory_a_30"].isna().any()


def test_standardize_zero_mean_unit_var():
    df = _make_df(n=100)
    X = standardize_matrix(df, SENSORY_VARS)
    assert X.shape == (100, 60)
    np.testing.assert_allclose(X.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(X.std(axis=0), 1.0, atol=1e-10)
