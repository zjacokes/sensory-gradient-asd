# How reproducible are sensory subgroups in autism?

Analysis code for our [2026 medRxiv preprint](https://doi.org/10.64898/2026.04.29.26352062) on sensory profiles and insula connectivity. This repository documents the analysis reported in that version of the paper.

We started with a question about the Sensory Profile questionnaire. If we use one group of participants to define sensory subtypes, can we recover those same subtypes in a second group?

We tested k-means and spectral clustering with two through eight clusters, using both individual questionnaire items and quadrant scores. The group assignments varied considerably across resamples. In the preprint, we used the first spectral embedding coordinate as a continuous sensory score for the imaging analysis. The clustering results alone leave open how many continuous dimensions are useful.

## Run the behavioral analysis with synthetic data

From the repository root, with Conda and Make installed:

```bash
conda env create -f environment.yml
conda activate sensory-gradient
python -m pip install -e .
make all
make test
```

The [Makefile](Makefile) generates synthetic questionnaire responses and runs the first three scripts. The output lets you inspect the analysis and file formats. Reproducing the estimates in the paper requires the study data.

| Output | Script | Directory |
| --- | --- | --- |
| Cluster separation and stability by cluster count | `01_run_clustering.py` | `outputs/clustering/` |
| Scree plots, quadrant overlays and sensitivity to neighborhood size | `02_run_spectral_embedding.py` | `outputs/embedding/` |
| Item correlations with the sensory score | `03_feature_importance.py` | `outputs/feature_importance/` |

## How we checked the cluster assignments

Spectral clustering assigns labels to the participants in the graph. To evaluate a held-out participant, we needed a rule for assigning a label using the training sample.

On each split, we clustered the training participants and trained a five-nearest-neighbor classifier to predict their labels from the questionnaire responses. We then labeled the held-out participants twice, once with that classifier and once by clustering them independently. We measured agreement with the adjusted Rand index.

This comparison depends on both the clustering and the classifier. The [methods note](docs/knn_extension.md) describes the other approaches we tried.

## Imaging analysis

The preprint reports questionnaire data from 223 autistic participants. Of those, 63 had the data needed for the imaging analysis. Higher sensory scores were associated with weaker insula–sensorimotor connectivity during a biological motion task. We did not detect the same association at rest.

The imaging analysis is a separate step requiring AFNI, participant-level connectivity maps and covariates. The model includes a sensory score by sex interaction and a random intercept for each site and scanner combination.

```text
Connectivity ~ ASD_Eig1_Severity * sex + age + gca + mean_fd + pds_resid + (1 | site_scanner)
```

| Step | Entry point |
| --- | --- |
| Prepare the participant table | `build_datatable()` in [`lmer_export.py`](src/sensory_gradient/lmer_export.py) |
| Fit voxelwise mixed models | `afni/run_3dLMEr_analysis_biopoint_eigen1.sh` |
| Inspect leave-one-out estimates and Cook’s distance | `scripts/05_postprocess_lmer.py` |

## Study data and citation

The ACE GENDAAR consortium collected the study data. See the NIMH Data Archive collections for [Wave 1](https://nda.nih.gov/edit_collection.html?id=2021) and [Wave 2](https://nda.nih.gov/edit_collection.html?id=2804) for access information. We thank the participants and their families.

If you use this work, please cite [Jacokes et al. (2026)](https://doi.org/10.64898/2026.04.29.26352062). Citation metadata is in [CITATION.cff](CITATION.cff).

Code is licensed under [MIT](LICENSE). Documentation and figures are licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
