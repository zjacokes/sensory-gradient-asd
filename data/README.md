# Data

## Synthetic data

The `synthetic/` subdirectory contains a generator script that produces
Sensory Profile-shaped data suitable for running the full pipeline without
access to real participant data.

```bash
python data/synthetic/make_synthetic.py         # default: n_asd=223, n_control=130
python data/synthetic/make_synthetic.py --n-asd 50 --n-control 30 --seed 7
```

Output files:

| File | n | Description |
|---|---|---|
| `synthetic_sensory_asd.csv` | 223 | Items driven by a continuous latent severity dimension |
| `synthetic_sensory_control.csv` | 130 | Items vary independently; no dominant latent axis |
| `synthetic_sensory_all.csv` | 353 | Combined, no `severity_latent` column |

The ASD-like generator draws latent severity from Beta(2, 5) (right-skewed;
most participants toward lower severity) and maps each of the 60 items
through quadrant-specific loadings plus Gaussian noise. Sensitivity and
Avoiding items carry the strongest loadings (0.80 and 0.75 respectively),
consistent with the empirical feature importance results (paper Tables 5 & 6).

The control-like generator produces items with no common latent axis,
with a weak second-dimension structure embedded in the Seeking quadrant —
replicating the smooth gradient along the second spectral axis observed
in non-ASD participants (paper Figure 2, bottom row).

## Real data

The real Sensory Profile data are shared publicly at the NIMH Data Archive (NDA).

[Access the Wave 1 data](https://nda.nih.gov/edit_collection.html?id=2021) & 
[Access the Wave 2 data](https://nda.nih.gov/edit_collection.html?id=2804)

Column naming convention for real data:

| Column | Description |
|---|---|
| `record_number` | Participant ID |
| `group` | 1 = ASD, 2 = Sibling, 3 = Control |
| `sensory_a_1` … `sensory_a_60` | Sensory Profile items (Likert 1–5) |
| `interview_age_sensory_adol` | Age at sensory assessment (months) |
| `sex` | 1 = Male, 2 = Female |

## .gitignore

Real participant data files are excluded from version control. If you place
real data here, ensure it is covered by `.gitignore` before committing.
