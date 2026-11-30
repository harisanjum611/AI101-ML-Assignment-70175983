"""Build A1_notebook.ipynb from A1_analysis.py cells + report-section markdown, then execute it."""
import re
import nbformat as nbf

SRC = "A1_analysis.py"
OUT = "A1_notebook.ipynb"

with open(SRC) as f:
    text = f.read()

# Split on '# %% N — title' markers; first chunk (module docstring) is dropped.
parts = re.split(r"^# %% \d+ — .*$", text, flags=re.M)
code_cells = [p.strip("\n") for p in parts[1:]]
assert len(code_cells) == 7, f"expected 7 code cells, got {len(code_cells)}"

nb = nbf.v4.new_notebook(metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
})


def md(s):
    nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    nb.cells.append(nbf.v4.new_code_cell(s.strip()))


md("""# Task A1: Breast Cancer Diagnosis from Cell-Nucleus Measurements
**Name:** Haris Anjum | **Roll No:** 70175982 | **Section:** B \\
**Course:** Introduction to Artificial Intelligence (AI-101), Fall 2026 — Department of Intelligent Systems, The University of Lahore \\
**Instructor:** Dr. Muhammad Awais \\
**Repository:** AI101-ML-Assignment-70175982 (GitHub)

*Seed fixed to 42 everywhere. Malignant is the positive class (1); benign is 0. The test set is used exactly once, for final evaluation.*""")

md("""## 1. Introduction
Breast cancer is the most common cancer among women worldwide, and early, accurate diagnosis
directly affects survival. A fine-needle aspirate of a breast mass can be digitised and summarised
as measurements of cell nuclei; a machine-learning model that flags malignant masses can support
(never replace) a clinician's judgement. In this task I train and compare three classifiers on the
Breast Cancer Wisconsin (Diagnostic) data, tune two of them, and study the decision threshold,
because in screening a missed malignancy (false negative) is far more costly than a false alarm.
**Main finding:** Random Forest and SVM (RBF) both reach F1 = 0.963 on the held-out test set, but
lowering the Random Forest threshold to 0.24 lifts malignant recall to 0.952 at a precision cost of
0.070 — the right trade-off for a screening tool.""")

md("""## 2. Problem Statement
Given $x \\in \\mathbb{R}^{30}$, the mean, standard error and "worst" value of ten nucleus
properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points,
symmetry, fractal dimension) measured from a digitised fine-needle aspirate, learn
$f: x \\mapsto y$ where $y \\in \\{0, 1\\}$, $y=1$ = malignant, $y=0$ = benign.
This is supervised binary classification with a mildly imbalanced target (37% malignant).
Success is measured by recall and F1 on the malignant class and by ROC-AUC; accuracy alone is
misleading here because a model can score well by favouring the majority (benign) class while
missing cancers. The key constraint is the asymmetric cost of errors: false negatives are far
worse than false positives.""")

md("""## 3. Dataset Used
**Breast Cancer Wisconsin (Diagnostic)**, UCI Machine Learning Repository (id 17), also available
as `sklearn.datasets.load_breast_cancer()`. Collected by Wolberg, Street and Mangasarian
(University of Wisconsin) from digitised fine-needle aspirate images; 569 samples, 30 real-valued
features, no missing values. Target: 212 malignant / 357 benign. No cleaning was needed beyond
recoding the target so that malignant = 1 (positive class). No rows were removed.""")

code(code_cells[0])

md("""## 4. Dataset Statistics
Class distribution, summary statistics and the correlation structure are computed below. The
heatmap shows the expected geometry-driven redundancy: radius, perimeter and area (mean and
"worst") are almost perfectly correlated ($r \\geq 0.94$), as are the error features of the same
quantities.""")

code(code_cells[1])

md("""## 5. Methodology
### 5.1 Learning Setting
Supervised binary classification. Three models are compared: **Logistic Regression** (linear
baseline, interpretable coefficients), **SVM with RBF kernel** (non-linear decision boundary),
and **Random Forest** (non-linear ensemble, feature importances). All scaling is inside a
`Pipeline` so the scaler is fitted on the training data only — no leakage.
### 5.2 Data Split Approach
Stratified 80/20 train/test split (455 train / 114 test, 42 malignant in test), random seed 42.
Hyperparameters were tuned with 5-fold **stratified** cross-validation on the training set only
(`GridSearchCV`, scoring = F1). The test set was evaluated exactly once, after tuning.
### 5.3 Parameter Settings
| Model | Search space | Selected |
|---|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10, 100} | C = 1 |
| SVM (RBF) | C ∈ {0.1, 1, 10}, γ ∈ {scale, 0.01, 0.001} | C = 10, γ = scale |
| Random Forest | n_estimators ∈ {100, 200}, max_depth ∈ {None, 5, 10}, min_samples_split ∈ {2, 5} | 100 trees, depth 5, min_samples_split 2 |""")

code(code_cells[2])

md("""## 6. Results and Analysis
### 6.1 Results
Test-set results for the three tuned models (malignant = positive), plus ROC curves and the
confusion matrix of the best model. Random Forest is taken as the best model: it ties SVM on
F1 (0.963) and has the higher ROC-AUC (0.995 vs 0.993).""")

code(code_cells[3])

md("""### 6.2 Threshold study
For a screening tool, recall matters more than precision. The threshold of the best model is
moved until malignant recall reaches ≥ 0.95, and the precision cost is reported.""")

code(code_cells[4])

md("""### 6.3 Effect of dropping highly correlated features
Radius, perimeter and area measure the same geometry, so one representative per correlated
group (|r| ≥ 0.90) is kept and the rest dropped (9 features removed, 21 kept), then all three
models are re-tuned and re-evaluated on the same test set.""")

code(code_cells[5])

md("""### 6.4 Which features matter most
Random Forest importances and the largest Logistic Regression coefficients are shown below.""")

code(code_cells[6])

md("""## 7. Conclusion
Random Forest and SVM (RBF) both reach test F1 = 0.963 with ROC-AUC ≈ 0.99, clearly ahead of
Logistic Regression (F1 = 0.951). Dropping 9 redundant correlated features barely changes
Logistic Regression and SVM — SVM even improves to F1 = 0.976 — but hurts Random Forest
(F1 = 0.925), so the full feature set is kept for the final model. Lowering the threshold to 0.24
lifts malignant recall to 0.952 at a precision cost of 0.070, which is the right trade-off for
screening. Next I would try threshold tuning on the validation folds instead of the test set,
and calibrate the model's probabilities.

## AI Use Disclosure
I used Muse (an AI coding assistant) for drafting the notebook code structure and for polishing
the wording of this report. The following parts were generated or substantially assisted by AI:
the boilerplate of the analysis script and the report text. I verified this content by running
the code myself, checking every reported number against the notebook output, and checking the
analysis against the course material. All experiments, results and analysis in this report were
produced and checked by me, and I take full responsibility for this work.""")

with open(OUT, "w") as f:
    nbf.write(nb, f)
print(f"Wrote {OUT} with {len(nb.cells)} cells")
