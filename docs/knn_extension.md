# Extending Spectral Clustering to Test Sets: The KNN Bridge

> This document explains the methodological problem of computing cross-validated
> stability metrics for spectral clustering, describes three candidate solutions,
> defends the choice made in the paper, and provides a worked implementation
> with comparison. It is intended for a reader who wants to understand **why**
> the code in `src/sensory_gradient/stability.py` is written the way it is.

---

## 1. The Problem

Spectral clustering is **transductive**. The algorithm operates on a graph
constructed from all observed data points: it builds a kNN adjacency matrix,
computes the normalized graph Laplacian, extracts eigenvectors, and runs
k-means on those eigenvectors. The embedding is a property of the *entire
sample* used to build the graph. No single data point has a "score" that
exists independently of its neighbors.

This creates an immediate problem for cross-validated stability analysis.
Standard cluster stability metrics — in particular, the Adjusted Rand Index
(ARI) — measure whether the clustering labels assigned to held-out data in
one resample agree with labels from another resample or from a full-sample
reference. To compute ARI on a test set, you need cluster labels for test-set
subjects. But those subjects were not part of the graph used to produce the
embedding, so strictly speaking, they have no position in that embedding.

For **k-means**, this problem does not arise: the cluster centroids are
inductive, and `KMeans.predict()` assigns any new point to the nearest
centroid without requiring the full dataset. For **spectral clustering**, a
solution must be constructed.

This is not a minor technical detail. The choice of out-of-sample extension
directly determines what question the ARI is answering, and therefore what
"stability" means. We evaluated three options before selecting the approach
used in the paper.

---

## 2. Three Candidate Solutions

### 2.1 Hungarian-Aligned Refit

**Procedure**: On each cross-validation fold, run the spectral embedding and
k-means independently on the *training set*, then independently on the *test
set*. Align the test-set cluster labels to the training-set labels using the
Hungarian algorithm (which solves the optimal label permutation by maximizing
the confusion matrix overlap). Compute ARI between the aligned test labels and
a full-sample reference.

**What it measures**: Whether the full-sample cluster solution and the
test-subset's independent solution assign corresponding subjects to
corresponding groups.

**The limitation**: The Hungarian alignment step conflates two distinct sources
of variance — genuine instability (the solution changes shape) and label
permutation (the same solution gets different integer labels). For clustered
data with high k, the permutation problem can mask real instability.
Additionally, comparing a test-set solution to a full-sample reference
introduces a dependency between what is being evaluated and what it is being
evaluated against. The ARI is therefore informative, but it is not a clean
generalization test.

**Implementation**: `stability_ari_hungarian_refit()` in
`src/sensory_gradient/stability.py`.

---

### 2.2 Nyström Extension

**Procedure**: Compute the training-set spectral embedding via the normalized
Laplacian eigenvectors. For each test-set point, approximate its position in
the *training* eigenspace using the Nyström formula:

```
φ_test ≈ K_test_train · Φ_train · Λ⁻¹
```

where `Φ_train` are the training eigenvectors, `Λ` the corresponding
eigenvalues, and `K_test_train` is an approximate kernel row (here: the
row-normalized kNN adjacency between test and training points). After
projection, run k-means in the combined training+test eigenspace and extract
test-set labels.

**What it measures**: Whether test points, when placed into the coordinate
system defined by the training graph, fall into the same regions as the
training clusters.

**The limitation**: The test set is forced to live in the *training*
embedding's coordinate system. This is a strong assumption: if the data
geometry in the test set differs slightly from the training set (due to
sampling variation), the Nyström projection may misrepresent the test points'
true local structure. More importantly, Nyström cannot answer the split-half
predictability question — it cannot ask whether *two independent embeddings*
of different subsets of the data agree.

**Implementation**: `stability_ari_nystrom()` in
`src/sensory_gradient/stability.py`.

---

### 2.3 KNN Classifier Bridge (Method Used in the Paper)

**Procedure**:

1. Fit spectral clustering on the **training set** → `lab_train`.
2. Fit a KNN classifier on `(X_train, lab_train)` in **raw feature space**.
   The classifier learns which raw sensory patterns correspond to which
   cluster labels, using the training set as a labeled set.
3. Apply the classifier to raw `X_test` → `lab_pred`.
4. Independently run spectral clustering on `X_test` → `lab_indep`.
5. Compute `ARI(lab_indep, lab_pred)`.

**What it measures**: *If I had only the test set, would I arrive at the same
cluster assignments that the training-set neighborhood structure predicts?*
This is split-half predictability — the strongest generalization test of the
three, because:

- Both the reference (`lab_pred`) and the evaluation target (`lab_indep`) are
  derived from the test set without any dependence on the full-sample solution.
- The raw-feature KNN classifier is internally consistent with the kNN graph
  used to build the Laplacian: both rely on local neighborhood structure in
  the same Euclidean metric on standardized sensory items.
- No coordinate-system alignment is required; the comparison is made entirely
  in label space.

**Why this is the right question**: For a sensory subtype to be clinically
meaningful, it must be identifiable from a new sample. The KNN bridge
directly tests this: it asks whether a new patient cohort, clustered
independently, would be sorted into the same groups that the original
cohort's neighborhood structure predicts. Hungarian refit and Nyström do not
ask this question cleanly — they both require the test set to be referenced
against the training embedding or a full-sample solution.

**Implementation**: `stability_ari_knn_bridge()` in
`src/sensory_gradient/stability.py`.

---

## 3. Parameter Choices

All parameters were held constant across all k values and diagnostic groups.

| Parameter | Value | Rationale |
|---|---|---|
| Resampling scheme | ShuffleSplit | 100 independent random splits |
| Test fraction | 0.20 | 80/20 train-test, consistent with k-fold at k=5 |
| n_splits | 100 | Sufficient to estimate ARI mean and SD reliably |
| KNN classifier neighbors | 5 | Minimal; chosen to be smaller than SPEC_KNN (10) to reduce bias toward the graph structure and be sensitive to local variation |
| KMeans n_init | 20 | Reduces sensitivity to random centroid initialization |
| Random state (ShuffleSplit) | 42 | Reproducible across runs |

---

## 4. Interpretation in the Context of the Paper

For both k-means and spectral clustering, and across all values of k tested
(2–8), feature levels (items, quadrants), and diagnostic groups (ASD,
non-ASD), the stability ARI was uniformly low (mean ARI ≤ 0.34 for spectral;
Table 2 in the paper). This was true under all three estimators, including
Hungarian refit and the KNN bridge.

This is the critical point: the low ARI is not a consequence of the choice of
stability estimator. It is a property of the data. The sensory data do not
form stable clusters under any methodologically reasonable definition of
stability, because the underlying geometry is continuous rather than discrete.
The stability analysis was therefore interpretively decisive rather than
merely confirmatory.

---

## 5. Why ARI Rather Than NMI or V-Measure?

The Adjusted Rand Index was chosen over other clustering agreement metrics for
three reasons:

1. **Chance correction**: ARI is corrected for chance agreement (expected value
   = 0 under random labeling). NMI and V-measure are not chance-corrected and
   systematically overestimate agreement for higher k.
2. **Symmetry**: ARI is symmetric — `ARI(A, B) = ARI(B, A)`. This is
   important for split-half predictability, where neither labeling is the
   "reference."
3. **Interpretability**: ARI = 1 indicates perfect agreement; ARI = 0 indicates
   chance-level agreement. This scale maps naturally to the stability
   interpretation.

---

## 6. Comparison of the Three Methods

The notebook `notebooks/03_knn_extension_demo.ipynb` provides a full worked
comparison of all three methods on synthetic data. The key finding is:

- For **clearly clustered data** (two Gaussian blobs), all three methods
  produce high ARI (> 0.5) at k = 2, confirming that each method correctly
  identifies a stable solution when one exists.
- For **continuous manifold data** (the setting found in real sensory data),
  all three methods produce low ARI (< 0.35) at k = 2–8, confirming that the
  instability conclusion is robust to the choice of extension method.
- The KNN bridge tends to be slightly **more conservative** (lower ARI) than
  the Nyström extension on clustered data, because independently re-clustering
  the test set introduces additional sampling variance. This conservatism is a
  feature, not a bug: it sets a higher bar for what counts as a "stable"
  solution.

---

## 7. Full Algorithm (as implemented)

```python
from sklearn.model_selection import ShuffleSplit
from sklearn.manifold import SpectralEmbedding
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import adjusted_rand_score
import numpy as np

def stability_ari_knn_bridge(X, method, k, knn=10,
                              n_splits=100, test_size=0.20, seed=42):
    splitter = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    aris = []

    for train_idx, test_idx in splitter.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]

        if method == "kmeans":
            # KMeans is inductive: centroids generalize directly
            km = KMeans(n_clusters=k, n_init=20).fit(X_tr)
            lab_pred = km.predict(X_te)
            lab_indep = KMeans(n_clusters=k, n_init=20).fit_predict(X_te)

        elif method == "spectral":
            # Step 1: cluster training set in spectral space
            spec = SpectralEmbedding(n_components=2, affinity="nearest_neighbors",
                                     n_neighbors=knn)
            X_tr_spec = spec.fit_transform(X_tr)
            lab_tr = KMeans(n_clusters=k, n_init=20).fit_predict(X_tr_spec)

            # Step 2: bridge to test set via KNN classifier on raw features
            clf = KNeighborsClassifier(n_neighbors=5).fit(X_tr, lab_tr)
            lab_pred = clf.predict(X_te)

            # Step 3: independently cluster test set
            spec_te = SpectralEmbedding(n_components=2, affinity="nearest_neighbors",
                                        n_neighbors=knn)
            X_te_spec = spec_te.fit_transform(X_te)
            lab_indep = KMeans(n_clusters=k, n_init=20).fit_predict(X_te_spec)

        # Step 4: compare
        aris.append(adjusted_rand_score(lab_indep, lab_pred))

    return float(np.mean(aris)), float(np.std(aris))
```

See `notebooks/03_knn_extension_demo.ipynb` for a visualization of this
process with synthetic data, including scatter plots of the training and
test embeddings, the KNN-predicted labels, and the independent test-set
clusters.
