"""
05_postprocess_lmer.py
======================
Post-process 3dLMEr outputs: extract cluster-mean connectivity values,
run leave-one-out (LOO) interaction stability, and compute Cook's D
influence diagnostics.

Reproduces Tables 8 and 9 in the paper.

This script consumes the outputs of the AFNI 3dLMEr analysis
(``afni/run_3dLMEr_analysis_biopoint_eigen1.sh``) and the cluster masks
extracted from the significant interaction clusters.

Usage:
    python scripts/05_postprocess_lmer.py \
        --datatable   outputs/lmer/dataTable_dAI.tsv \
        --clustmeans  outputs/lmer/cluster_means_dAI.csv \
        --seed        dAI \
        --n-clusters  6 \
        --out-dir     outputs/lmer/diagnostics
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def read_datatable(path: str) -> pd.DataFrame:
    """Load a 3dLMEr-formatted dataTable TSV."""
    return pd.read_csv(path, sep="\t")


def read_cluster_means(path: str, prefix: str) -> pd.DataFrame:
    """
    Load a CSV of per-subject cluster mean connectivity values.

    Expected columns: Subj, <prefix>_clust1, <prefix>_clust2, …
    """
    return pd.read_csv(path)


def merge_dataset(datatable: pd.DataFrame, cluster_means: pd.DataFrame) -> pd.DataFrame:
    return datatable.merge(cluster_means, on="Subj", how="inner")


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def _build_formula(y: str, eig: str, sex: str, covars: list) -> str:
    covar_terms = []
    for c in covars:
        if c.lower() in ["site", "scanner", "site_scanner", "site.scanner"]:
            covar_terms.append(f"C({c})")
        else:
            covar_terms.append(c)
    formula = f"{y} ~ {eig} * {sex}"
    if covar_terms:
        formula += " + " + " + ".join(covar_terms)
    return formula


def _find_interaction_term(params: list, eig: str, sex: str) -> str:
    candidates = [
        p for p in params
        if ((f"{eig}:" in p and f"{sex}[" in p) or
            (f"{sex}[" in p and f":{eig}" in p))
    ]
    if not candidates:
        candidates = [p for p in params if p in (f"{eig}:{sex}", f"{sex}:{eig}")]
    if len(candidates) != 1:
        raise ValueError(
            f"Could not uniquely identify interaction term.\n"
            f"Candidates={candidates}\nParams={params}"
        )
    return candidates[0]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def cluster_diagnostics(
    df: pd.DataFrame,
    y: str,
    eig: str,
    sex: str,
    covars_with_site: list,
    covars_no_site: list,
    force_sex_order: tuple = ("F", "M"),
    verbose: bool = True,
) -> list:
    """
    For a single cluster outcome variable *y*:

    1. Fit OLS with and without site covariate.
    2. Extract the interaction coefficient (eig × sex) and p-value.
    3. Cook's D: flag participants exceeding 4/n threshold.
    4. LOO resampling: refit n times, record interaction coefficient range
       and whether the sign ever flips.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain Subj, *y*, *eig*, *sex*, and all covariates.
    y : str
        Column name of the cluster-mean connectivity outcome.
    eig : str
        Column name for the sensory eigenvector (``ASD_Eig1_Severity``).
    sex : str
        Column name for biological sex (``sex``).
    covars_with_site : list
        Covariates including the site variable.
    covars_no_site : list
        Covariates excluding site.
    force_sex_order : tuple
        Ensures consistent categorical reference level.
    verbose : bool

    Returns
    -------
    list of dicts — one row per model variant (WITH_SITE, NO_SITE).
    """
    rows = []
    for label, covars in [("WITH_SITE", covars_with_site), ("NO_SITE", covars_no_site)]:
        formula = _build_formula(y=y, eig=eig, sex=sex, covars=covars)
        cols_needed = [y, eig, sex] + covars + ["Subj"]
        d = df[cols_needed].dropna().copy()

        if force_sex_order is not None:
            d[sex] = pd.Categorical(
                d[sex].astype(str), categories=list(force_sex_order)
            )

        model = smf.ols(formula, data=d).fit()
        params = model.params.index.tolist()
        inter_term = _find_interaction_term(params, eig=eig, sex=sex)

        beta = float(model.params[inter_term])
        pval = float(model.pvalues[inter_term])

        # Cook's D
        infl = model.get_influence()
        cooks_d = infl.cooks_distance[0]
        n = d.shape[0]
        cooks_thr = 4.0 / n
        cooks_max = float(np.max(cooks_d))
        cooks_nflag = int(np.sum(cooks_d > cooks_thr))

        # LOO
        loo_betas = []
        for subj in d["Subj"].values:
            dd = d.loc[d["Subj"] != subj]
            m = smf.ols(formula, data=dd).fit()
            loo_betas.append(float(m.params[inter_term]))
        loo_arr = np.array(loo_betas)
        loo_min = float(np.min(loo_arr))
        loo_max = float(np.max(loo_arr))

        eps = 1e-12
        sign_full = np.sign(beta) if abs(beta) > eps else 0.0
        sign_flip = bool(np.any(np.sign(loo_arr) != sign_full)) if sign_full != 0.0 else True

        row = dict(
            cluster=y, model=label, n=n,
            interaction_term=inter_term,
            beta_interaction=beta, p_interaction=pval,
            cooksD_max=cooks_max, cooksD_threshold=cooks_thr, cooksD_nflag=cooks_nflag,
            loo_beta_min=loo_min, loo_beta_max=loo_max, loo_sign_flip=sign_flip,
        )
        rows.append(row)

        if verbose:
            print(f"  [{y}] {label}")
            print(f"    interaction: {inter_term}")
            print(f"    β = {beta:.4f}  p = {pval:.4g}")
            print(f"    Cook's D: max={cooks_max:.4f}  flagged>{cooks_thr:.4f}: {cooks_nflag}/{n}")
            print(f"    LOO β ∈ [{loo_min:.4f}, {loo_max:.4f}]  sign_flip={sign_flip}")

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datatable",  required=True, help="Path to 3dLMEr dataTable TSV.")
    parser.add_argument("--clustmeans", required=True, help="CSV of per-subject cluster mean values.")
    parser.add_argument("--seed",       required=True, help="Seed label (dAI, vAI, PI).")
    parser.add_argument("--n-clusters", required=True, type=int)
    parser.add_argument("--eig",        default="ASD_Eig1_Severity")
    parser.add_argument("--sex",        default="sex")
    parser.add_argument("--out-dir",    default="outputs/lmer/diagnostics")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    datatable = read_datatable(args.datatable)
    clustmeans = read_cluster_means(args.clustmeans, prefix=args.seed)
    df = merge_dataset(datatable, clustmeans)

    COVARS_WITH_SITE = ["age", "gca", "mean_fd", "site_scanner"]
    COVARS_NO_SITE   = ["age", "gca", "mean_fd"]

    all_rows = []
    for k in range(1, args.n_clusters + 1):
        y = f"{args.seed}_clust{k}"
        if y not in df.columns:
            print(f"  Skipping {y} (not found in data).")
            continue
        print(f"\n{'='*50}")
        rows = cluster_diagnostics(
            df, y=y, eig=args.eig, sex=args.sex,
            covars_with_site=COVARS_WITH_SITE,
            covars_no_site=COVARS_NO_SITE,
        )
        all_rows.extend(rows)

    out_df = pd.DataFrame(all_rows)
    out_path = os.path.join(args.out_dir, f"diagnostics_{args.seed}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nDiagnostics saved: {out_path}")


if __name__ == "__main__":
    main()
