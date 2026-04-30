# sensory-gradient-asd

**Code and methodology for "Autism Sensory Profiles Predict Stimulus-Evoked Insula Connectivity"**
(medRxiv, 2026 — DOI: *https://doi.org/10.64898/2026.04.29.26352062*)

[![CI](https://github.com/zjacokes/sensory-gradient-asd/actions/workflows/ci.yml/badge.svg)](https://github.com/zjacokes/sensory-gradient-asd/actions)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/docs%2Ffigures-CC%20BY--NC--ND%204.0-lightgrey.svg)](LICENSE-docs)

---

## What this repo demonstrates

1. **A reproducible cluster-stability protocol** that goes beyond silhouette scores: Hopkins clusterability, permuted-silhouette null testing, GMM-BIC unimodality, and cross-validated ARI across 100 resamples, each of which answers a distinct question about whether cluster solutions are real or artifactual.

2. **A principled extension of a transductive method (spectral clustering) to held-out data** using a KNN classifier bridge, enabling proper split-half predictability testing. This is compared against two alternative extensions (Hungarian-aligned refit, Nyström approximation) in `docs/knn_extension.md` and `notebooks/03_knn_extension_demo.ipynb`.

3. **A clean handoff from a learned latent variable to voxel-wise neuroimaging analysis**: the first spectral eigenvector is exported as a continuous covariate for AFNI's `3dLMEr`, with PDS residualization, tiered scan-quality control, and mean-centering documented and scripted end-to-end.

---

## Plain-language summary

Sensory processing is frequently disrupted in autism spectrum disorder (ASD), but researchers disagree about whether sensory differences are best described as a set of discrete *subtypes* (e.g., "over-responsive," "under-responsive") or as positions along a continuous spectrum. This distinction matters because subtypes that do not replicate across samples cannot guide clinical decision-making.

We applied unsupervised clustering and spectral manifold analysis to item-level Sensory Profile questionnaire data from a large cohort of autistic participants (n = 223). Clustering failed under all tested configurations: silhouette scores were uniformly poor, and solutions were unstable across resamples. When we abandoned categorical assumptions and instead computed a spectral embedding of the data, a clear unidimensional structure emerged: a continuous severity gradient organized by sensory sensitivity and sensation avoidance. This gradient was robust to perturbation resampling and to the choice of kNN graph construction parameter.

To determine whether this gradient had neurobiological relevance, we used voxel-wise linear mixed-effects modeling of insula-seeded functional connectivity (n = 63 autistic participants). The sensory severity gradient predicted a significant decoupling between the insula and sensorimotor cortices during externally driven biological motion perception, but not during resting state, which indicates that sensory-related neural hypoconnectivity is context-dependent rather than intrinsic. A significant sex-by-sensory gradient interaction suggested that this connectivity-behavior relationship was stronger in autistic males than in autistic females.

---

## TL;DR for methodologists

- K-means and spectral clustering failed to produce separable and/or stable subtypes across all k ∈ {2,…,8}, both feature levels (items, quadrants), and both diagnostic groups. Silhouette ≤ 0.10 (k-means) and cross-validated ARI ≤ 0.34 (spectral) throughout.
- Spectral embedding revealed a dominant first eigenvector accounting for the leading dimension of Sensory Profile variation in ASD, stable across k ∈ {5, 8, 10, 12, 15} (Pearson r > 0.95; Table 3).
- The first eigenvector predicted insula–sensorimotor decoupling during biological motion perception (dAI: q = 0.009, PI: q = 0.049), with a significant sex-moderated interaction, and no effect at rest (q ≈ 1.0).

---

## Quick start

```bash
git clone https://github.com/zjacokes/sensory-gradient-asd.git
cd sensory-gradient-asd
conda env create -f environment.yml
conda activate sensory-gradient
pip install -e .

# Generate synthetic data and run the full pipeline
make synthetic
make all
```

To run only the tests:
```bash
make test
```

---

## The data

### Instrument

The [Sensory Profile](https://www.pearsonclinical.com/therapy/products/100000822/sensory-profile.html) (Dunn, 1999) is a 60-item caregiver-report questionnaire. Items are rated on a five-point Likert scale (1 = *never*, 5 = *always*) and organized into four quadrants reflecting Dunn's sensory processing framework:

| Quadrant | n items | Description |
|---|---|---|
| Low Registration (Q1) | 15 | Under-responsivity; does not notice stimuli others detect |
| Sensation Seeking (Q2) | 15 | Active pursuit of sensory input |
| Sensory Sensitivity (Q3) | 15 | Over-responsivity; distress in response to sensory stimuli |
| Sensation Avoiding (Q4) | 15 | Proactive strategies to reduce sensory input |

### Cohort

| Sample | n | Description |
|---|---|---|
| Full behavioral cohort | 223 autistic participants | Sensory Profile + behavioral measures; used for clustering and spectral embedding |
| Imaging subsample | 63 autistic participants (32F, 31M) | Subset with complete sensory, motion, and covariate data; used for 3dLMEr analysis |

Data were collected as part of the [ACE GENDAAR](https://ace-missed.org) consortium.

### Data access

The real Sensory Profile data is shared publicly via the NIMH Data Archive (NDA).

[Access the Wave 1 data](https://nda.nih.gov/edit_collection.html?id=2021)
[Access the Wave 2 data](https://nda.nih.gov/edit_collection.html?id=2804)

- Alternatively, replication on your own dataset requires only a CSV with columns `sensory_a_1` through `sensory_a_60` and a `group` column encoding diagnostic status (1 = ASD, 3 = Control). See `data/synthetic/` for a working example.

The synthetic data in `data/synthetic/` were generated to match the shape and marginal distributions of the real data and can be used to run the full pipeline end-to-end without access to participant data.

---

## Methodological decision tree

The analysis proceeded in stages, with each stage motivated by what the previous stage revealed.

### Stage 1: Does the data cluster at all?

Before running k-means or spectral clustering, we assessed whether the Sensory Profile item data exhibited any cluster tendency. The Hopkins statistic (Hopkins & Skellam, 1954) tests the null hypothesis that the data are uniformly distributed in feature space (H ≈ 0.5 = random; H → 1 = clusterable). Sensory Profile data from both ASD and non-ASD groups showed Hopkins statistics consistent with the absence of strong cluster tendency.

### Stage 2: K-means clustering

For each diagnostic group and feature level (items, quadrants), we ran k-means with k ∈ {2, …, 8}. For each k, four metrics were computed:

- **Silhouette score** (Rousseeuw, 1987): mean ratio of intra-cluster cohesion to nearest-cluster separation. Range: [−1, 1]. Higher is better.
- **Calinski-Harabasz index** (Calinski & Harabasz, 1974): ratio of between-cluster to within-cluster dispersion. Higher is better.
- **Davies-Bouldin index** (Davies & Bouldin, 1979): mean similarity between each cluster and its most similar neighbor. Lower is better.
- **Cross-validated stability ARI**: split-half predictability across 100 ShuffleSplit resamples (see below).

K selection criterion: maximum silhouette score among solutions where the smallest cluster contains ≥ 7% of n (minimum cluster fraction threshold). This threshold prevents trivially small or degenerate clusters from being reported as stable solutions.

For ASD item-level data, silhouette scores ranged from 0.030 to 0.102 across k values; these values represent poor geometric separation that did not improve with any k.

### Stage 3: Spectral clustering

Spectral clustering uses the structure of the data's kNN graph rather than raw Euclidean distances, making it sensitive to non-linear manifold geometry that k-means misses. For each group and feature level, we:

1. Standardized the 60-item matrix.
2. Constructed a symmetric kNN graph (k = 10, binary connectivity weights).
3. Computed the normalized graph Laplacian: L = I − D^{−1/2} A D^{−1/2}.
4. Extracted the 2 eigenvectors corresponding to the smallest non-zero eigenvalues.
5. Ran k-means on the resulting 2D embedding.

Spectral scree plots (Laplacian eigenvalue spectra) showed smooth, gap-free eigenvalue growth for the ASD group, which is characteristic of continuous manifold structure rather than discrete subtypes.

### Stage 4: Why the clustering failed, and what to do next

Clustering failure is informative when it is methodologically reliable. The evidence for continuous geometry (rather than inadequate methods) came from three convergent sources:

1. Hopkins statistics indicated low clusterability in the raw feature space.
2. Spectral scree plots showed no eigenvalue gap (no discrete clusters in the graph).
3. GMM-BIC comparison preferred a one-component model for the ASD Eig1 distribution over a two-component model.

This motivated abandoning categorical assumptions and instead treating the first spectral eigenvector as a continuous sensory severity score.

### Stage 5: The spectral gradient as a latent variable

The first spectral eigenvector (Eig1) is the dominant latent dimension of Sensory Profile variation in the ASD group. It was:

- Sign-aligned so that higher values correspond to higher total sensory scores.
- Validated by kNN sensitivity (correlations > 0.95 across k ∈ {5, 8, 10, 12, 15}).
- Validated by perturbation-bootstrap stability (mean bootstrap correlation > 0.95 across 200 resamples).
- Shown to be independent of age, sex, IQ, ADOS CSS, and behavioral measures (all |ρ| ≤ 0.23, p > 0.08 except age ρ = 0.38, p = 0.003).

Feature importance (Spearman ρ between each item and Eig1) showed that the strongest contributors were items from the Sensory Sensitivity and Sensation Avoiding quadrants, reflecting anticipatory sensory regulation (e.g., avoidance of crowds, noisy environments, and visually dense contexts).

---

## Extending spectral clustering to test sets for ARI computation

Spectral clustering is transductive: the embedding is defined only for the points used to build the graph. Computing cross-validated ARI requires cluster labels for held-out test points. We extended the embedding using a **KNN classifier bridge**:

1. Cluster the training set in spectral embedding space → `lab_train`.
2. Fit a KNN classifier (n_neighbors = 5) on raw `(X_train, lab_train)`.
3. Predict test-set labels from raw `X_test` → `lab_pred`.
4. Independently cluster the test set in its own spectral embedding → `lab_indep`.
5. Compute `ARI(lab_indep, lab_pred)`.

The question being asked: *if I had only the test set, would I arrive at the same cluster assignments that the training-set neighborhood structure predicts?* This is split-half predictability, which presents a stricter test than k-fold CV because both the reference and the target are derived independently from the test set.

We compared this approach against two alternatives (Hungarian-aligned refit, Nyström approximation). All three produced qualitatively identical conclusions: low ARI throughout, consistent with continuous rather than discrete data geometry.

**For a full methodological treatment, see [`docs/knn_extension.md`](docs/knn_extension.md).**  
**For a worked interactive comparison, see [`notebooks/03_knn_extension_demo.ipynb`](notebooks/03_knn_extension_demo.ipynb).**

---

## From embedding to brain: the 3dLMEr handoff

The first spectral eigenvector served as the primary sensory predictor in voxel-wise linear mixed-effects models fitted with AFNI's `3dLMEr` (Chen et al., 2013).

### Model specification

```
Connectivity ~ ASD_Eig1_Severity * sex + age + gca + mean_fd + pds_resid + (1 | site_scanner)
```

| Term | Type | Notes |
|---|---|---|
| `ASD_Eig1_Severity` | Fixed, continuous | First spectral eigenvector; centered |
| `sex` | Fixed, categorical | Biological sex (Male/Female) |
| `ASD_Eig1_Severity * sex` | Interaction | Primary test of sex moderation |
| `age` | Fixed, continuous | Age (in months); centered |
| `gca` | Fixed, continuous | Differential Ability Scale - Greater Conceptual Ability score; centered |
| `mean_fd` | Fixed, continuous | Mean framewise displacement; centered |
| `pds_resid` | Fixed, continuous | Pubertal Development Scale total score, residualized against age |
| `(1 \| site_scanner)` | Random intercept | Six site-scanner levels; two sites split pre/post scanner upgrade |

### Why PDS is age-residualized

Pubertal development (measured by the Pubertal Development Scale) covaries strongly with age in this developmental cohort. Including raw PDS would introduce multicollinearity with the age covariate. Age-residualized PDS preserves the variance in pubertal development unexplained by chronological age, capturing individual differences in pubertal timing rather than simply recapitulating the age effect.

### Why site is a random effect

Two data collection sites upgraded scanners partway through data collection and were therefore treated as separate site-scanner units (six levels in total). Modeling site as a random effect rather than a fixed effect allows the model to borrow information across sites while accounting for unknown systematic differences in scanner characteristics. This imposes no assumptions about harmonization.

### Cluster-level inference

Voxel-wise statistical maps for the interaction term were thresholded at a cluster-forming threshold of p < 0.005 (two-tailed, uncorrected) with a minimum cluster size of 20 voxels. Macro-anatomical labels were assigned using AFNI's `whereami` tool with the Eickhoff-Zilles N27 macro labels atlas.

### Post-hoc stability (Tables 8 & 9 in the paper)

Significant clusters were further validated by:

- **Leave-one-out (LOO) resampling**: the interaction coefficient was re-estimated 63 times (once per participant excluded). Clusters where the sign of the interaction reversed in any LOO iteration were flagged as potentially driven by individual leverage.
- **Cook's D**: participants exceeding the 4/n threshold were identified. No primary sensorimotor cluster exhibited a sign reversal under LOO, and maximum Cook's D values ranged from 0.13 to 0.45.

---

## Reproducing the paper

| Paper output | Script | Output file |
|---|---|---|
| Table 2 (k-sweep results) | `scripts/01_run_clustering.py` | `outputs/clustering/table2_full_k_sweep.csv` |
| Table 3 (kNN sensitivity) | `scripts/02_run_spectral_embedding.py` | `outputs/embedding/table3_knn_sensitivity.csv` |
| Tables 5 & 6 (feature importance) | `scripts/03_feature_importance.py` | `outputs/feature_importance/table_feature_importance_*.csv` |
| Figure 1 (scree plots) | `scripts/02_run_spectral_embedding.py` | `outputs/embedding/fig1_scree_*.pdf` |
| Figure 2 (quadrant overlays) | `scripts/02_run_spectral_embedding.py` | `outputs/embedding/fig2_quadrant_overlays_*.pdf` |
| dataTable for 3dLMEr | `scripts/04_export_for_3dlmer.py` | `outputs/lmer/dataTable_*.tsv` |
| Tables 8 & 9 (LOO, Cook's D) | `scripts/05_postprocess_lmer.py` | `outputs/lmer/diagnostics/diagnostics_*.csv` |
| 3dLMEr voxel-wise maps | `afni/run_3dLMEr_analysis_biopoint_eigen1.sh` | requires real data + AFNI |

---

## Repository structure

```
sensory-gradient-asd/
├── src/sensory_gradient/     # Installable Python package
│   ├── config.py             # All parameters: Q_MAP, k-sweep, stability
│   ├── preprocessing.py      # Imputation, quadrant scoring, standardization
│   ├── spectral_embedding.py # Embedding, kNN sensitivity, perturbation stability
│   ├── kmeans_clustering.py  # k-sweep: metrics, k-selection, null testing
│   ├── stability.py          # KNN bridge, Hungarian refit, Nyström comparison
│   ├── feature_importance.py # Spearman ρ on Eig1, bootstrap CIs, loading mass
│   └── lmer_export.py        # Build 3dLMEr dataTable TSV
├── scripts/                  # Numbered pipeline scripts (reproduce paper tables/figures)
├── afni/                     # AFNI shell scripts (separate runtime)
├── notebooks/                # Pedagogical walkthroughs and KNN extension demo
├── data/synthetic/           # Synthetic data generator (no real data committed)
├── docs/
│   ├── knn_extension.md      # Full methodological treatment of the stability design
│   ├── methods.md            # Long-form methods narrative
│   └── reproducing_paper.md  # Table-by-table reproduction guide
└── tests/                    # pytest suite (runs on synthetic data in CI)
```

---

## Citation

If you use this code or methodology, please cite:

```bibtex
@article{jacokes2026autism,
  title   = {Autism Sensory Profiles Predict Stimulus-Evoked Insula Connectivity},
  author  = {Jacokes, Zachary and Beeler-Duden, Stefen and Lawson, Sophie and
             Eilbott, Jeffrey and {Van Horn}, John Darrell and Pelphrey, Kevin and
             {The GENDAAR Research Consortium}},
  journal = {medRxiv},
  year    = {2026},
  doi     = {https://doi.org/10.64898/2026.04.29.26352062}
}
```

---

## License

Code: [MIT License](LICENSE)

Documentation and figures (`docs/`, `notebooks/`): [CC BY-NC-ND 4.0](LICENSE-docs)

---

## Acknowledgments

Data were collected as part of the ACE GENDAAR consortium. We thank the participants and their families.
