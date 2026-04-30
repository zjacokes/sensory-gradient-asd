"""
03_feature_importance.py
========================
Compute Spearman ρ between each Sensory Profile item and the first
spectral eigenvector (Eig1), with bootstrap 95% CIs.

Reproduces Tables 5 (ASD) and 6 (non-ASD) in the paper.

Usage:
    python scripts/03_feature_importance.py \
        --asd-csv  data/synthetic/synthetic_sensory_asd.csv \
        --ctl-csv  data/synthetic/synthetic_sensory_control.csv \
        --out-dir  outputs/feature_importance
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sensory_gradient.config import (
    BOOT_SEED, N_BOOT_LOADINGS, RANDOM_STATE, SENSORY_VARS, SPEC_KNN,
)
from sensory_gradient.feature_importance import (
    feature_importance_table, loading_mass_summary,
)
from sensory_gradient.preprocessing import (
    add_quadrants, impute_items, load_sensory_csv, standardize_matrix, subset_group,
)
from sensory_gradient.spectral_embedding import (
    align_sign, compute_spectral_embedding,
)


def run_group(df: pd.DataFrame, group_name: str, out_dir: str) -> pd.DataFrame:
    df = impute_items(df, SENSORY_VARS)
    df, _ = add_quadrants(df)
    X = standardize_matrix(df, SENSORY_VARS)
    X_spec = compute_spectral_embedding(X, knn=SPEC_KNN, random_state=RANDOM_STATE)
    eig1 = align_sign(X_spec[:, 0], df["Total_Sensory_SumQuads"].values)
    df = df.copy()
    df["Item_Spec1"] = eig1

    imp = feature_importance_table(
        df, eig_col="Item_Spec1",
        group_name=group_name,
        n_boot=N_BOOT_LOADINGS,
        seed=BOOT_SEED,
    )

    path = os.path.join(out_dir, f"table_feature_importance_{group_name}.csv")
    imp.to_csv(path, index=False)
    print(f"  Feature importance saved: {path}")

    summary = loading_mass_summary(imp, cuts=(5, 10, 15, 20, 30, 60))
    print(f"  Loading mass summary ({group_name}):\n{summary.to_string(index=False)}")

    return imp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asd-csv", required=True)
    parser.add_argument("--ctl-csv", required=True)
    parser.add_argument("--asd-value", default=1, type=int)
    parser.add_argument("--ctl-value", default=3, type=int)
    parser.add_argument("--out-dir", default="outputs/feature_importance")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.asd_csv == args.ctl_csv:
        df_all = load_sensory_csv(args.asd_csv)
        df_asd = subset_group(df_all, args.asd_value)
        df_ctl = subset_group(df_all, args.ctl_value)
    else:
        df_asd = load_sensory_csv(args.asd_csv)
        df_ctl = load_sensory_csv(args.ctl_csv)

    for df, gname in [(df_asd, "ASD"), (df_ctl, "Control")]:
        print(f"\n=== {gname} (n={len(df)}) ===")
        run_group(df, gname, args.out_dir)


if __name__ == "__main__":
    main()
