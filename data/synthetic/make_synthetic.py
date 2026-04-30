"""
Synthetic Sensory Profile data generator for sensory-gradient-asd.

Generates two groups:
  - ASD-like: 60 Likert items organized around a single latent severity
    dimension, producing the crescent-shaped continuous manifold observed
    in the real data.
  - Control-like: items vary independently across contexts with no dominant
    latent structure, replicating the absence of a clear manifold in non-ASD
    participants.

Output: data/synthetic/synthetic_sensory_asd.csv
        data/synthetic/synthetic_sensory_control.csv

Usage:
    python data/synthetic/make_synthetic.py
    python data/synthetic/make_synthetic.py --n-asd 200 --n-control 130 --seed 42
"""

import argparse
import os
import numpy as np
import pandas as pd

# -------------------------------------------------------------------------------------
# Quadrant membership — mirrors Sensory Profile in the paper's appendix / Q_MAP in src/
# -------------------------------------------------------------------------------------
Q_MAP = {
    "LowReg": [3,6,12,15,21,23,36,37,39,41,44,45,52,55,59],
    "Seeking": [2,4,8,10,14,17,19,28,30,32,40,42,47,50,58],
    "Sensitivity": [7,9,13,16,20,22,25,27,31,33,34,48,51,54,60],
    "Avoiding": [1,5,11,18,24,26,29,35,38,43,46,49,53,56,57],
}

# Loading strengths per quadrant on the latent severity axis.
# In the real data, Sensitivity and Avoiding dominate the first eigenvector;
# LowReg contributes moderately; Seeking is mostly noise or weakly negative.
QUADRANT_LOADINGS = {
    "LowReg":       0.45,
    "Seeking":      0.05,
    "Sensitivity":  0.80,
    "Avoiding":     0.75,
}

def _item_to_quadrant(item_num: int) -> str:
    for q, items in Q_MAP.items():
        if item_num in items:
            return q
    raise ValueError(f"Item {item_num} not in any quadrant")


def _continuous_to_likert(x: np.ndarray, lo: float = 1.0, hi: float = 5.0) -> np.ndarray:
    """Clip and round a continuous signal to the Likert range [lo, hi]."""
    return np.clip(np.round(x), lo, hi).astype(int)


def make_asd_group(n: int = 223, seed: int = 42) -> pd.DataFrame:
    """
    Generate ASD-like sensory profiles.

    Each participant's response on item i is driven primarily by a single
    latent severity score (drawn from a right-skewed Beta distribution,
    consistent with sensory over-reactivity being common but distributed),
    plus quadrant-specific structure and Gaussian noise.

    The resulting data organizes along a continuous unidimensional manifold
    in spectral embedding space — replicating the empirical finding.
    """
    rng = np.random.default_rng(seed)

    # Right-skewed latent severity: most participants clustered toward lower
    # severity, tail extending toward high severity.
    severity = rng.beta(a=2.0, b=5.0, size=n)   # range ~ [0, 1]

    rows = []
    for i in range(n):
        s = severity[i]
        record = {"record_number": f"ASD_{i+1:04d}", "group": 1, "severity_latent": s}

        for item_num in range(1, 61):
            q = _item_to_quadrant(item_num)
            loading = QUADRANT_LOADINGS[q]

            # Base signal: linear function of severity, scaled to Likert range
            signal = 1.0 + loading * s * 4.0

            # Item-level noise (heteroscedastic: noisier at extreme scores)
            noise_sd = 0.60 + 0.25 * abs(s - 0.5)
            x = signal + rng.normal(0, noise_sd)

            # Seeking items slightly negatively loaded (some participants
            # reduce seeking as avoidance increases)
            if q == "Seeking":
                x = (5.0 - x) * 0.3 + x * 0.7 + rng.normal(0, 0.3)

            record[f"sensory_a_{item_num}"] = _continuous_to_likert(
                np.array([x]), lo=1, hi=5
            )[0]

        rows.append(record)

    return pd.DataFrame(rows)


def make_control_group(n: int = 130, seed: int = 99) -> pd.DataFrame:
    """
    Generate non-ASD control-like sensory profiles.

    Items vary independently across contexts with no dominant latent severity
    axis — consistent with the empirical finding that control spectral
    embeddings do not reveal a clear unidimensional manifold.  A weak
    second-dimension structure is embedded in the Seeking quadrant to
    replicate the smooth gradient observed along the second spectral axis
    in non-ASD participants (noted in the paper's Figure 2 discussion).
    """
    rng = np.random.default_rng(seed)

    # Weak, independent per-quadrant tendencies
    rows = []
    for i in range(n):
        # Weak second-dimension driver (Seeking quadrant only)
        seeking_dim = rng.beta(2.0, 2.0)

        record = {"record_number": f"CTL_{i+1:04d}", "group": 3, "severity_latent": np.nan}

        for item_num in range(1, 61):
            q = _item_to_quadrant(item_num)

            if q == "Seeking":
                # Weak unidimensional structure on dim 2
                signal = 1.0 + 0.35 * seeking_dim * 4.0
            else:
                # Purely context-specific, no common axis
                signal = rng.uniform(1.5, 3.8)

            x = signal + rng.normal(0, 0.85)
            record[f"sensory_a_{item_num}"] = _continuous_to_likert(
                np.array([x]), lo=1, hi=5
            )[0]

        rows.append(record)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Sensory Profile data.")
    parser.add_argument("--n-asd", type=int, default=223)
    parser.add_argument("--n-control", type=int, default=130)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__)),
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Generating ASD group (n={args.n_asd}, seed={args.seed})...")
    df_asd = make_asd_group(n=args.n_asd, seed=args.seed)
    asd_path = os.path.join(args.out_dir, "synthetic_sensory_asd.csv")
    df_asd.to_csv(asd_path, index=False)
    print(f"  Saved: {asd_path}")

    print(f"Generating Control group (n={args.n_control}, seed={args.seed + 57})...")
    df_ctl = make_control_group(n=args.n_control, seed=args.seed + 57)
    ctl_path = os.path.join(args.out_dir, "synthetic_sensory_control.csv")
    df_ctl.to_csv(ctl_path, index=False)
    print(f"  Saved: {ctl_path}")

    # Combined file for single-load convenience
    df_all = pd.concat([df_asd.drop(columns=["severity_latent"]),
                        df_ctl.drop(columns=["severity_latent"])],
                       ignore_index=True)
    all_path = os.path.join(args.out_dir, "synthetic_sensory_all.csv")
    df_all.to_csv(all_path, index=False)
    print(f"  Saved: {all_path}")
    print("Done.")


if __name__ == "__main__":
    main()
