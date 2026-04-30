"""
01_run_clustering.py
====================
Run the full k-means and spectral clustering k-sweep on both ASD and
non-ASD groups, at both item and quadrant feature levels.

Reproduces Table 2 in the paper.

Usage (synthetic data):
    python scripts/01_run_clustering.py \
        --asd-csv  data/synthetic/synthetic_sensory_asd.csv \
        --ctl-csv  data/synthetic/synthetic_sensory_control.csv \
        --out-dir  outputs/clustering

Usage (real data):
    python scripts/01_run_clustering.py \
        --asd-csv  /path/to/sensory_pds.csv \
        --ctl-csv  /path/to/sensory_pds.csv \
        --group-col group --asd-value 1 --ctl-value 3 \
        --out-dir  outputs/clustering
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sensory_gradient.config import (
    K_MAX, K_MIN, N_SPLITS_STABILITY, RANDOM_STATE, SENSORY_VARS, SPEC_KNN,
    TEST_SIZE_STABILITY,
)
from sensory_gradient.kmeans_clustering import choose_k, evaluate_k_sweep
from sensory_gradient.preprocessing import (
    add_quadrants, impute_items, load_sensory_csv, standardize_matrix, subset_group,
)


def run_group(
    df: pd.DataFrame,
    group_name: str,
    out_dir: str,
    stability_method: str = "knn_bridge",
) -> pd.DataFrame:
    """Run the full k-sweep for one diagnostic group."""
    os.makedirs(out_dir, exist_ok=True)

    df = impute_items(df, SENSORY_VARS)
    df, quad_cols = add_quadrants(df)

    X_items = standardize_matrix(df, SENSORY_VARS)
    X_quads = standardize_matrix(df, quad_cols)

    all_rows = []
    for level_name, X in [("items", X_items), ("quadrants", X_quads)]:
        for method in ["kmeans", "spectral"]:
            print(f"  [{group_name}] {level_name} / {method} — k sweep {K_MIN}–{K_MAX} ...")
            if method == "spectral" and stability_method == "nystrom":
                sm = "nystrom"
            else:
                sm = stability_method

            dfk = evaluate_k_sweep(
                X=X,
                method=method,
                knn=SPEC_KNN,
                k_min=K_MIN,
                k_max=K_MAX,
                n_splits=N_SPLITS_STABILITY,
                test_size=TEST_SIZE_STABILITY,
                seed=RANDOM_STATE,
                stability_method=sm if method == "spectral" else stability_method,
            )

            dfk.insert(0, "group", group_name)
            dfk.insert(1, "feature_level", level_name)
            dfk.insert(2, "method", method)
            all_rows.append(dfk)

            fname = f"k_sweep_{group_name}_{level_name}_{method}.csv"
            dfk.to_csv(os.path.join(out_dir, fname), index=False)

            choice = choose_k(dfk)
            print(f"    → selected k = {choice['selected_k']} ({choice['reason']})")

    return pd.concat(all_rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="k-means and spectral k-sweep (Table 2).")
    parser.add_argument("--asd-csv",  required=True, help="Path to ASD group CSV.")
    parser.add_argument("--ctl-csv",  required=True, help="Path to Control group CSV.")
    parser.add_argument("--group-col", default="group")
    parser.add_argument("--asd-value", default=1, type=int)
    parser.add_argument("--ctl-value", default=3, type=int)
    parser.add_argument("--out-dir",  default="outputs/clustering")
    parser.add_argument(
        "--stability-method",
        default="knn_bridge",
        choices=["knn_bridge", "hungarian_refit", "nystrom"],
        help="Stability ARI estimator (default: knn_bridge, as used in the paper).",
    )
    args = parser.parse_args()

    print("Loading data...")
    if args.asd_csv == args.ctl_csv:
        df_all = load_sensory_csv(args.asd_csv)
        df_asd = subset_group(df_all, args.asd_value)
        df_ctl = subset_group(df_all, args.ctl_value)
    else:
        df_asd = load_sensory_csv(args.asd_csv)
        df_ctl = load_sensory_csv(args.ctl_csv)

    print(f"ASD n={len(df_asd)}, Control n={len(df_ctl)}")

    results = []
    for df, gname in [(df_asd, "ASD"), (df_ctl, "Control")]:
        print(f"\n=== {gname} ===")
        r = run_group(df, gname, args.out_dir, stability_method=args.stability_method)
        results.append(r)

    full_table = pd.concat(results, ignore_index=True)
    summary_path = os.path.join(args.out_dir, "table2_full_k_sweep.csv")
    full_table.to_csv(summary_path, index=False)
    print(f"\nFull results saved to: {summary_path}")


if __name__ == "__main__":
    main()
