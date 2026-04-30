# AFNI Analysis Scripts

This directory contains the shell scripts used for voxel-wise linear
mixed-effects modeling with AFNI's `3dLMEr`. These scripts require a working
AFNI installation (tested with AFNI container via Apptainer/Singularity) and
the real participant data. They cannot be run on the synthetic data.

---

## Prerequisites

- AFNI (≥ 2024) — tested via `afni_ub24.sif` Apptainer image
- Apptainer/Singularity for containerized execution
- Python 3.10+ with the `sensory-gradient` environment activated
- Preprocessed fMRI data in BIDS-adjacent format (see below)

## Directory structure expected

```
data/fmri/insula/biopoint/          ← per-subject seed FC maps (NIfTI)
data/phenotypic/insula_FC_pheno.csv ← age, sex, IQ, PDS, group
data/phenotypic/site_scanner_remap.csv ← site-scanner level assignments
data/phenotypic/sensory_full/sensory_eigenvectors_final.csv ← Eig1 scores
data/fmri/QC_stuff/good_fmri_runs-2.csv ← volume-threshold QC flags
scratch/.../biopoint_timeseries/    ← fMRIPrep confounds TSVs (for mean FD)
```

## Step 1: Create the gray-matter mask

```bash
python create_mask_biopoint.py
```

This generates `outputs/biopoint_mask_gm_thr030.nii.gz` — a gray-matter mask
thresholded at 0.30 probability using MNI152 (Mazziotta et al., 2001). The
mask is required by `3dLMEr` to restrict the voxel-wise search space.

## Step 2: Export the data table

From the repo root:

```bash
python scripts/04_export_for_3dlmer.py \
    --img-dir    data/fmri/insula/biopoint \
    --pheno-csv  data/phenotypic/insula_FC_pheno.csv \
    --site-csv   data/phenotypic/site_scanner_remap.csv \
    --eigen-csv  data/phenotypic/sensory_full/sensory_eigenvectors_final.csv \
    --confounds-dir scratch/.../biopoint_timeseries \
    --qc-csv     data/fmri/QC_stuff/good_fmri_runs-2.csv \
    --out-dir    outputs/lmer
```

This produces `outputs/lmer/dataTable_dAI.tsv`, `dataTable_vAI.tsv`, and
`dataTable_PI.tsv` — one per insula seed.

## Step 3: Run 3dLMEr

```bash
bash afni/run_3dLMEr_analysis_biopoint_eigen1.sh
```

Edit the configuration block at the top of the script to match your local
directory structure. The model fitted is:

```
Connectivity ~ ASD_Eig1_Severity * sex + age + gca + mean_fd + pds_resid
               + (1 | site_scanner)
```

with general linear tests for:
- `slope_Sev_Fem`: main effect of sensory severity in females
- `slope_Sev_Mal`: main effect of sensory severity in males
- `sex_diff_F-M`: main effect of sex
- `int_Sev_Sex`: sensory severity × sex interaction (primary result)

Outputs are NIfTI statistical maps (one per seed).

## Step 4: Cluster correction and labeling

Thresholding was performed interactively in AFNI using `3dClusterize` with:

- Cluster-forming threshold: p < 0.005 (two-tailed, voxel-wise uncorrected)
- Minimum cluster size: 20 voxels
- Map: the `int_Sev_Sex` sub-brick of the 3dLMEr output

Region labels were assigned using `whereami` with the Eickhoff-Zilles N27
macro labels atlas:

```bash
whereami -atlas EZ_N27 -coord_file peak_coords.txt -tab
```

Because these commands were run interactively, they are not scripted here.
The resulting cluster table (Table 7 in the paper) is reproduced in
`docs/methods.md`.

## Step 5: Post-hoc diagnostics

```bash
python scripts/05_postprocess_lmer.py \
    --datatable   outputs/lmer/dataTable_dAI.tsv \
    --clustmeans  outputs/lmer/cluster_means_dAI.csv \
    --seed        dAI \
    --n-clusters  6 \
    --out-dir     outputs/lmer/diagnostics
```

Produces LOO stability and Cook's D tables (Tables 8 & 9 in the paper).

---

## Model rationale

See `docs/methods.md` for a full explanation of every modeling choice,
including why PDS is age-residualized, why site is treated as a random effect,
and how the scan quality control tiering works.
