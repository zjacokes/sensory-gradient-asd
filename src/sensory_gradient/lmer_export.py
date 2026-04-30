"""
sensory_gradient.lmer_export
==============================
Build the dataTable TSV that AFNI's 3dLMEr consumes.

This module encapsulates the Python-side data preparation pipeline that
runs before the AFNI shell script:

  - Load phenotypic, site/scanner, and eigenvector CSVs.
  - Filter to ASD-only participants.
  - Residualize PDS scores against age (age-residualized puberty measure).
  - Tiered QC: prefer runs that meet volume threshold, then minimize FD.
  - Mean-center all continuous covariates.
  - Write a TSV with columns in the exact order 3dLMEr expects.

The output TSV is consumed by ``afni/run_3dLMEr_analysis_biopoint_eigen1.sh``.
"""

from __future__ import annotations

import glob
import os
import re
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _clean_id(s) -> str:
    return str(s).replace("sub-", "").strip()


def _subject_from_fname(fname: str) -> Optional[str]:
    m = re.search(r"sub-([A-Za-z0-9]+)_task-biopoint", os.path.basename(fname))
    return _clean_id(m.group(1)) if m else None


def _run_from_fname(fname: str) -> float:
    m = re.search(r"_run-([0-9]+)", os.path.basename(fname))
    return int(m.group(1)) if m else float("nan")


def _get_mean_fd(nifti_path: str, confounds_dir: str) -> Optional[float]:
    """Read mean framewise displacement from fMRIPrep confounds TSV."""
    try:
        fname = os.path.basename(nifti_path)
        bids_match = re.search(r"(sub-[^_]+_task-[^_]+(?:_run-[^_]+)?)", fname)
        if not bids_match:
            return None
        bids_stem = bids_match.group(1)
        confounds_path = os.path.join(
            confounds_dir, f"{bids_stem}_desc-confounds_timeseries.tsv"
        )
        if not os.path.exists(confounds_path):
            return None
        return float(pd.read_csv(confounds_path, sep="\t")["framewise_displacement"].mean())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main export function
# ---------------------------------------------------------------------------

def build_datatable(
    img_dir: str,
    pheno_csv: str,
    site_csv: str,
    eigen_csv: str,
    confounds_dir: str,
    qc_csv: str,
    seed: str,
    out_path: str,
) -> pd.DataFrame:
    """
    Prepare and write the 3dLMEr dataTable for a single insula seed.

    Steps
    -----
    1. Load and filter phenotypic data (ASD only).
    2. Residualize PDS against age (removes developmental confound from
       puberty score while preserving the puberty variance unexplained
       by age).
    3. Merge site/scanner remap and eigenvector scores.
    4. Discover NIfTI connectivity maps for the specified seed.
    5. Tiered QC: select one scan per subject — prefer runs meeting the
       volume-threshold criterion, then minimize mean FD.
    6. Mean-center all continuous covariates (required by 3dLMEr).
    7. Write TSV with InputFile as the last column (3dLMEr convention).

    Model specification (written to console):
        Connectivity ~ ASD_Eig1_Severity * sex + age + gca + mean_fd
                       + pds_resid + (1 | site_scanner)

    Parameters
    ----------
    img_dir : str
        Directory containing seed-specific NIfTI FC maps.
    pheno_csv : str
    site_csv : str
    eigen_csv : str
    confounds_dir : str
    qc_csv : str
    seed : str
        Insula seed label (``'dAI'``, ``'vAI'``, or ``'PI'``).
    out_path : str
        Destination TSV path.

    Returns
    -------
    pd.DataFrame
        The table written to *out_path*.
    """
    # 1. Phenotypic
    pheno = pd.read_csv(pheno_csv, low_memory=False)
    for cand in ["subject_id", "participant_id", "subject", "sub"]:
        if cand in pheno.columns:
            pheno = pheno.rename(columns={cand: "Subj"})
            break
    pheno["Subj"] = pheno["Subj"].apply(_clean_id)
    pheno = pheno[pheno["group"].isin([1, "1", "ASD"])].copy()

    # Covariates
    if "int_age" in pheno.columns:
        pheno["age"] = pd.to_numeric(pheno["int_age"], errors="coerce")
    elif "age_in_months" in pheno.columns:
        pheno["age"] = pd.to_numeric(pheno["age_in_months"], errors="coerce") / 12.0
    if "gca_ss" in pheno.columns:
        pheno["gca"] = pd.to_numeric(pheno["gca_ss"], errors="coerce")
    elif "gca" in pheno.columns:
        pheno["gca"] = pd.to_numeric(pheno["gca"], errors="coerce")
    pheno["sex"] = (
        pheno["sex"]
        .replace({1: "M", 2: "F", "1": "M", "2": "F"})
        .astype(str)
        .str.upper()
        .map({"M": "M", "F": "F"})
    )

    # Residualize PDS against age
    pheno["pds_total"] = pd.to_numeric(pheno.get("pds_total"), errors="coerce")
    tmp = pheno[["Subj", "age", "pds_total"]].dropna()
    if not tmp.empty:
        age_c = tmp["age"] - tmp["age"].mean()
        pds = tmp["pds_total"]
        den = (age_c ** 2).sum()
        b = (age_c * pds).sum() / den if den != 0 else 0.0
        resid = pds - (pds.mean() + b * age_c)
        pheno = pheno.merge(
            pd.DataFrame({"Subj": tmp["Subj"], "pds_resid": resid.values}),
            on="Subj",
            how="left",
        )

    # 2. Site
    site = pd.read_csv(site_csv).rename(columns={"subject_id": "Subj"})
    site["Subj"] = site["Subj"].apply(_clean_id)
    df = pheno.merge(site[["Subj", "site_scanner"]], on="Subj", how="left")

    # 3. Eigenvectors
    eigen = pd.read_csv(eigen_csv)
    for cand in ["participant_id", "subject_id", "record_number"]:
        if cand in eigen.columns:
            eigen = eigen.rename(columns={cand: "Subj"})
            break
    eigen["Subj"] = eigen["Subj"].apply(_clean_id)
    df = df.merge(eigen[["Subj", "ASD_Eig1_Severity"]], on="Subj", how="left")

    # 4. Images & FD
    pattern = os.path.join(
        img_dir, f"sub-*_task-biopoint_*_desc-{seed}-fwhm6_seed.nii.gz"
    )
    files = glob.glob(pattern)
    img_df = pd.DataFrame([
        {
            "InputFile": f,
            "Subj": _subject_from_fname(f),
            "run_id_bids": _run_from_fname(f),
        }
        for f in files
        if _subject_from_fname(f)
    ])
    merged = img_df.merge(df, on="Subj", how="inner")
    merged["mean_fd"] = merged["InputFile"].apply(
        lambda p: _get_mean_fd(p, confounds_dir)
    )
    merged = merged.dropna(subset=["mean_fd"])

    # 5. Tiered QC
    try:
        qc = pd.read_csv(qc_csv)
        qc_id_col = next(
            c for c in ["subject_id", "participant_id", "sub"] if c in qc.columns
        )
        qc = qc.rename(columns={qc_id_col: "Subj"})
        qc["Subj"] = qc["Subj"].apply(_clean_id)
        qc["run_id_bids"] = pd.to_numeric(qc["run_id_bids"], errors="coerce")
        merged = merged.merge(
            qc[["Subj", "run_id_bids", "meets_volume_threshold"]],
            on=["Subj", "run_id_bids"],
            how="left",
        )
    except Exception:
        merged["meets_volume_threshold"] = False

    merged = merged.sort_values(
        by=["Subj", "meets_volume_threshold", "mean_fd"],
        ascending=[True, False, True],
    )
    best_run = merged.drop_duplicates(subset=["Subj"], keep="first")

    # 6. Final clean & mean-center
    q_vars = ["age", "gca", "mean_fd", "pds_resid", "ASD_Eig1_Severity"]
    for c in q_vars:
        best_run[c] = pd.to_numeric(best_run[c], errors="coerce")

    final = best_run.dropna(subset=q_vars + ["sex", "site_scanner"]).copy()
    for c in q_vars:
        final[c] = final[c] - final[c].mean()

    # 7. Write TSV (InputFile must be last — 3dLMEr convention)
    model_cols = [
        "Subj", "ASD_Eig1_Severity", "sex", "age", "gca",
        "mean_fd", "pds_resid", "site_scanner", "InputFile",
    ]
    out = final[model_cols].copy()
    out.to_csv(out_path, sep="\t", index=False, na_rep="NA")
    return out
