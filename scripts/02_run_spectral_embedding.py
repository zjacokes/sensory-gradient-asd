"""
02_run_spectral_embedding.py
============================
Compute spectral embeddings, kNN sensitivity, and perturbation-bootstrap
stability for both ASD and non-ASD groups.

Reproduces:
  - Figure 1 (PCA and spectral scree plots)
  - Figure 2 (spectral scatter with quadrant overlays)
  - Table 3 (kNN sensitivity correlations)

Usage:
    python scripts/02_run_spectral_embedding.py \
        --asd-csv  data/synthetic/synthetic_sensory_asd.csv \
        --ctl-csv  data/synthetic/synthetic_sensory_control.csv \
        --out-dir  outputs/embedding
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sensory_gradient.config import (
    RANDOM_STATE, SENSORY_VARS, SPEC_KNN, SPEC_KNN_GRID,
)
from sensory_gradient.preprocessing import (
    add_quadrants, impute_items, load_sensory_csv, standardize_matrix, subset_group,
)
from sensory_gradient.spectral_embedding import (
    align_sign,
    compute_laplacian_eigenvalues,
    compute_spectral_embedding,
    embedding_perturbation_stability,
    knn_sensitivity,
)


def plot_scree(group_name: str, X: np.ndarray, knn: int, out_dir: str):
    """PCA and spectral scree plot (Figure 1)."""
    pca = PCA(n_components=min(20, X.shape[1]))
    pca.fit(X)
    evr = pca.explained_variance_ratio_

    evals = compute_laplacian_eigenvalues(X, knn=knn, k_eigs=min(20, X.shape[0] - 2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(range(1, len(evr) + 1), evr, marker="o")
    axes[0].set_title(f"PCA Scree — {group_name}")
    axes[0].set_xlabel("Component")
    axes[0].set_ylabel("Explained variance ratio")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(1, len(evals) + 1), evals, marker="o")
    axes[1].set_title(f"Spectral Scree — {group_name} (kNN={knn})")
    axes[1].set_xlabel("Eigenvalue index (smallest first)")
    axes[1].set_ylabel("Laplacian eigenvalue")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            os.path.join(out_dir, f"fig1_scree_{group_name}.{ext}"),
            bbox_inches="tight", dpi=200,
        )
    plt.close(fig)
    print(f"  Scree plot saved for {group_name}.")


def plot_quadrant_overlays(
    group_name: str,
    X_spec: np.ndarray,
    df: pd.DataFrame,
    quad_cols: list,
    out_dir: str,
):
    """Spectral scatter colored by each quadrant score (Figure 2)."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for ax, q in zip(axes, quad_cols):
        sc = ax.scatter(X_spec[:, 0], X_spec[:, 1], c=df[q].values,
                        s=20, alpha=0.8, cmap="viridis")
        ax.set_title(q.replace("Quad_", "").replace("_", " "))
        ax.set_xlabel("Eig1")
        ax.set_ylabel("Eig2")
        plt.colorbar(sc, ax=ax, label="Quadrant score")
    fig.suptitle(f"Spectral Embedding with Quadrant Overlays — {group_name}", y=1.02)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            os.path.join(out_dir, f"fig2_quadrant_overlays_{group_name}.{ext}"),
            bbox_inches="tight", dpi=200,
        )
    plt.close(fig)
    print(f"  Quadrant overlay saved for {group_name}.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asd-csv",  required=True)
    parser.add_argument("--ctl-csv",  required=True)
    parser.add_argument("--group-col", default="group")
    parser.add_argument("--asd-value", default=1, type=int)
    parser.add_argument("--ctl-value", default=3, type=int)
    parser.add_argument("--out-dir",  default="outputs/embedding")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.asd_csv == args.ctl_csv:
        df_all = load_sensory_csv(args.asd_csv)
        df_asd = subset_group(df_all, args.asd_value)
        df_ctl = subset_group(df_all, args.ctl_value)
    else:
        df_asd = load_sensory_csv(args.asd_csv)
        df_ctl = load_sensory_csv(args.ctl_csv)

    knn_rows = []

    for df, gname in [(df_asd, "ASD"), (df_ctl, "Control")]:
        print(f"\n=== {gname} ===")
        df = impute_items(df, SENSORY_VARS)
        df, quad_cols = add_quadrants(df)
        X = standardize_matrix(df, SENSORY_VARS)

        # Scree plots
        plot_scree(gname, X, knn=SPEC_KNN, out_dir=args.out_dir)

        # Spectral embedding
        X_spec = compute_spectral_embedding(X, knn=SPEC_KNN, random_state=RANDOM_STATE)
        eig1 = align_sign(X_spec[:, 0], df["Total_Sensory_SumQuads"].values)
        df["Item_Spec1"] = eig1
        df["Item_Spec2"] = X_spec[:, 1]

        # Save embedding
        emb_path = os.path.join(args.out_dir, f"embedding_{gname}.csv")
        df[["Item_Spec1", "Item_Spec2"]].to_csv(emb_path, index=False)
        print(f"  Embedding saved: {emb_path}")

        # Quadrant overlays (Figure 2)
        plot_quadrant_overlays(gname, X_spec, df, quad_cols, args.out_dir)

        # kNN sensitivity (Table 3)
        knn_df = knn_sensitivity(X, knn_grid=SPEC_KNN_GRID, random_state=RANDOM_STATE)
        knn_df.insert(0, "group", gname)
        knn_rows.append(knn_df)
        print(f"  kNN sensitivity (Table 3):\n{knn_df.to_string(index=False)}")

        # Perturbation stability
        pert = embedding_perturbation_stability(X, knn=SPEC_KNN, n_boot=200, seed=RANDOM_STATE)
        print(f"  Eig1 perturbation stability: mean r = {pert['eig1_boot_corr_mean']:.4f} "
              f"± {pert['eig1_boot_corr_sd']:.4f}")

    # Save Table 3
    table3_path = os.path.join(args.out_dir, "table3_knn_sensitivity.csv")
    pd.concat(knn_rows, ignore_index=True).to_csv(table3_path, index=False)
    print(f"\nTable 3 saved: {table3_path}")


if __name__ == "__main__":
    main()
