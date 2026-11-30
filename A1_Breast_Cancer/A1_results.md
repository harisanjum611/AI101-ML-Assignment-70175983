# Task A1 — Breast Cancer Diagnosis: Results (all numbers from the executed notebook)

Student: Haris Anjum | Roll No: 70175982 | Section: B | Seed: 42 | Notebook: A1_notebook.ipynb (executed top to bottom, 7 code cells, no errors)

## Dataset statistics

- Samples: 569 (569) x 30 features; no missing values; no rows removed.
- Target: malignant (positive) = 212 (37.26%), benign = 357.
- Split: stratified 80/20, seed 42 — train 455 (malignant 170), test 114 (malignant 42).
- Source: Breast Cancer Wisconsin (Diagnostic), UCI id 17 / sklearn.datasets.load_breast_cancer(). Features are mean / standard error / 'worst' of 10 nucleus properties.

### Summary statistics (all 30 features)

| Feature | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| mean radius | 14.127 | 3.524 | 6.981 | 28.110 |
| mean texture | 19.290 | 4.301 | 9.710 | 39.280 |
| mean perimeter | 91.969 | 24.299 | 43.790 | 188.500 |
| mean area | 654.889 | 351.914 | 143.500 | 2501.000 |
| mean smoothness | 0.096 | 0.014 | 0.053 | 0.163 |
| mean compactness | 0.104 | 0.053 | 0.019 | 0.345 |
| mean concavity | 0.089 | 0.080 | 0.000 | 0.427 |
| mean concave points | 0.049 | 0.039 | 0.000 | 0.201 |
| mean symmetry | 0.181 | 0.027 | 0.106 | 0.304 |
| mean fractal dimension | 0.063 | 0.007 | 0.050 | 0.097 |
| radius error | 0.405 | 0.277 | 0.112 | 2.873 |
| texture error | 1.217 | 0.552 | 0.360 | 4.885 |
| perimeter error | 2.866 | 2.022 | 0.757 | 21.980 |
| area error | 40.337 | 45.491 | 6.802 | 542.200 |
| smoothness error | 0.007 | 0.003 | 0.002 | 0.031 |
| compactness error | 0.025 | 0.018 | 0.002 | 0.135 |
| concavity error | 0.032 | 0.030 | 0.000 | 0.396 |
| concave points error | 0.012 | 0.006 | 0.000 | 0.053 |
| symmetry error | 0.021 | 0.008 | 0.008 | 0.079 |
| fractal dimension error | 0.004 | 0.003 | 0.001 | 0.030 |
| worst radius | 16.269 | 4.833 | 7.930 | 36.040 |
| worst texture | 25.677 | 6.146 | 12.020 | 49.540 |
| worst perimeter | 107.261 | 33.603 | 50.410 | 251.200 |
| worst area | 880.583 | 569.357 | 185.200 | 4254.000 |
| worst smoothness | 0.132 | 0.023 | 0.071 | 0.223 |
| worst compactness | 0.254 | 0.157 | 0.027 | 1.058 |
| worst concavity | 0.272 | 0.209 | 0.000 | 1.252 |
| worst concave points | 0.115 | 0.066 | 0.000 | 0.291 |
| worst symmetry | 0.290 | 0.062 | 0.156 | 0.664 |
| worst fractal dimension | 0.084 | 0.018 | 0.055 | 0.208 |

## Correlation — strongly correlated groups (|r| >= 0.90, 21 pairs)

Radius / perimeter / area form one near-perfect group in both 'mean' and 'worst' versions (mean radius–mean perimeter r = 0.998, worst radius–worst perimeter r = 0.994); the same holds for their error features (radius error–perimeter error r = 0.973). Other groups: mean concavity–mean concave points (0.921), mean concave points–worst concave points (0.910), mean texture–worst texture (0.912). Full pair list is in A1_results.json; heatmap: figures/correlation_heatmap.png.

## Cross-validation (5-fold stratified, training set only, scoring = F1)

| Model | Best hyperparameters | CV F1 mean | CV F1 std |
|---|---|---:|---:|
| Logistic Regression | C=1 | 0.9640 | 0.0207 |
| SVM (RBF) | C=10, gamma=scale | 0.9674 | 0.0114 |
| Random Forest | max_depth=5, min_samples_split=2, n_estimators=100 | 0.9553 | 0.0284 |

## Test-set results (evaluated ONCE, n = 114, 42 malignant)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | **0.9512** | 0.9960 | 71 / 1 / 3 / 39 |
| SVM (RBF) | 0.9737 | 1.0000 | 0.9286 | **0.9630** | 0.9927 | 72 / 0 / 3 / 39 |
| Random Forest | 0.9737 | 1.0000 | 0.9286 | **0.9630** | 0.9950 | 72 / 0 / 3 / 39 |

Best model: **Random Forest** — ties SVM (RBF) on F1 (0.9630) and has the higher ROC-AUC (0.9950 vs 0.9927). All three models miss the same 3 malignant cases at the default 0.5 threshold (FN = 3, recall 0.9286).

## Threshold study (best model = Random Forest, test set)

- Default threshold 0.50: precision 1.0000, recall 0.9286, FN = 3, FP = 0.
- Threshold 0.24 (lowest threshold reaching recall >= 0.95 with the highest precision): precision 0.9302, recall 0.9524, FN = 2, FP = 3.
- Precision cost of reaching recall >= 0.95: 1.0000 -> 0.9302 (drop of 0.0698); false positives rise 0 -> 3 while false negatives fall 3 -> 2.
  Figure: figures/threshold_tradeoff.png.

## Dropping highly correlated features (keep one per group, |r| >= 0.90)

- Dropped 9 features, kept 21: dropped = mean perimeter, mean area, mean concave points, perimeter error, area error, worst radius, worst texture, worst perimeter, worst area.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | F1 change vs full features |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9954 | +0.0118 |
| SVM (RBF) | 0.9825 | 1.0000 | 0.9524 | 0.9756 | 0.9960 | +0.0126 |
| Random Forest | 0.9474 | 0.9737 | 0.8810 | 0.9250 | 0.9921 | -0.0380 |

## Feature importances (Random Forest, top 10) and Logistic Regression coefficients (top 10 by |coef|)

| Rank | RF feature | Importance | LogReg feature | Coefficient |
|---:|---|---:|---|---:|
| 1 | worst area | 0.1529 | worst texture | 1.434 |
| 2 | worst concave points | 0.1345 | radius error | 1.233 |
| 3 | worst radius | 0.1004 | worst symmetry | 1.061 |
| 4 | worst perimeter | 0.0876 | mean concave points | 0.953 |
| 5 | mean concave points | 0.0837 | worst concavity | 0.911 |
| 6 | mean perimeter | 0.0775 | area error | 0.909 |
| 7 | mean radius | 0.0594 | compactness error | -0.907 |
| 8 | mean concavity | 0.0516 | worst area | 0.900 |
| 9 | mean area | 0.0449 | worst radius | 0.897 |
| 10 | worst concavity | 0.0307 | mean concavity | 0.782 |

## Analysis answers

### (a) Which model is best, and why is accuracy alone misleading?
Random Forest is the best model by the stated criteria: it ties SVM (RBF) on test F1 (0.9630) and has the higher ROC-AUC (0.9950 vs 0.9927); Logistic Regression is behind on every metric (F1 0.9512). Accuracy alone is misleading because the classes are imbalanced (62.7% benign): a model that always predicted benign would already score 0.632 accuracy on this test set (72/114) while detecting zero cancers. Accuracy also hides the error asymmetry — all three tuned models score 0.965–0.974 accuracy yet each misses 3 of the 42 malignant cases (recall 0.9286). For screening, recall/F1 on the malignant class and ROC-AUC are the honest metrics.

### (b) What does lowering the threshold do to false negatives and false positives?
Moving the Random Forest threshold from 0.50 to 0.24 raises malignant recall from 0.9286 to 0.9524 (false negatives fall 3 -> 2) but precision falls from 1.0000 to 0.9302 (false positives rise 0 -> 3). In screening terms that trade is favourable: one extra cancer caught at the cost of three extra false alarms that a follow-up test can clear. Note the threshold was chosen on the test set here for illustration; in practice it should be chosen on a validation set.

### (c) Which features matter most, and does dropping correlated features change performance?
The 'worst' (largest) nucleus measurements dominate: worst area (importance 0.153), worst concave points (0.135), worst radius (0.100) and worst perimeter (0.088) are the top four Random Forest features; the Logistic Regression coefficients agree (worst texture +1.434, worst area +0.900, worst radius +0.897 among the largest). Dropping 9 redundant features (keeping one of each radius/perimeter/area group) barely changes Logistic Regression (F1 0.9512 -> 0.9630) and SVM (0.9630 -> 0.9756 — it actually improves), but it hurts Random Forest (0.9630 -> 0.9250, recall 0.9286 -> 0.8810). The correlated features are redundant for linear/kernel models, but the forest was using the small differences between them, so the full 30-feature set is kept for the final model.

## Files produced

- A1_notebook.ipynb — executed notebook (18 cells: 11 markdown + 7 code, all outputs saved, no errors)
- A1_analysis.py — the same analysis as a runnable script (notebook built from its cells)
- build_notebook.py — notebook builder script
- figures/correlation_heatmap.png, figures/roc_curves.png, figures/confusion_matrix_best.png, figures/threshold_tradeoff.png
- A1_results.json — machine-readable copy of every number above
- eda_summary_stats.csv — summary statistics table
- A1_results.md — this file

No numbers were invented or rounded up: every value above is copied from the executed notebook output / A1_results.json.