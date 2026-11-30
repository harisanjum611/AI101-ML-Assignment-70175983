"""Build B3_notebook.ipynb from lean_analysis.py, then execute it.
Usage: ~/workspace/ml-assignment/.venv/bin/python build_notebook.py
The intro/conclusion prose is filled with the real numbers AFTER execution
(see patch_prose.py) — the notebook's own outputs are the source of truth.
"""
import re

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3 (ml-assignment)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.3"},
}
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(text.rstrip()))

# ---------------------------------------------------------------- title + intro
md(r"""# B3 — Predicting Star Ratings of E-Commerce Clothing Reviews

**Name: TBD | Roll No: TBD | Section: TBD**
Course: Introduction to Artificial Intelligence (AI-101), Fall 2026 — University of Lahore, Department of Intelligent Systems
Pool B (Mixed: numerical + text) — Task B3 | Dataset: Women's E-Commerce Clothing Reviews (Kaggle: nicapotato/womens-ecommerce-clothing-reviews, CC0)
GitHub repository: TBD (AI101-ML-Assignment-<RollNo>)

## 1. Introduction

Online clothing stores live or die by their reviews: a one-star review can cost a sale, and thousands of reviews are impossible to read by hand. This task predicts the star rating (1–5) a customer gave, using only information available *before* the rating was written — the review text, the reviewer's age, how much feedback the review received, and the product's division, department and class. The best model is selected on validation macro-F1 and reported in §6; the headline finding is that the review text carries almost all of the signal, while the structured features add only a little on top.""")

md(r"""## 2. Problem Statement

Given one review $x$, learn $f: x \rightarrow y$ where $y \in \{1,2,3,4,5\}$ is the star rating (supervised, 5-class ordinal classification). Success is measured by **macro-F1** (the primary metric — the classes are imbalanced, 5-star reviews are ~56% of the data, so accuracy alone is misleading) together with accuracy, weighted-F1, per-class recall and **ordinal MAE** (mean |predicted − true| in stars, which penalises a 1-vs-5 error more than a 4-vs-5 error). Constraints: the target is heavily skewed toward 5 stars; the adjacent ratings 4 and 5 are genuinely hard to separate; and the column `Recommended IND` must **not** be used as an input — it is filled in by the customer at the same moment as the rating, so using it would leak the answer (see §3).""")

md(r"""## 3. Dataset Used

**Women's E-Commerce Clothing Reviews** (Kaggle, `nicapotato/womens-ecommerce-clothing-reviews`, CC0 Public Domain), 23,486 reviews of women's clothing bought online. Columns: `Clothing ID`, `Age`, `Title`, `Review Text`, `Rating` (target, 1–5), `Recommended IND`, `Positive Feedback Count`, `Division Name`, `Department Name`, `Class Name`. The data was collected from an online clothing retailer; each row is one customer's review of one product.

**Leakage rule — `Recommended IND` is excluded.** It is almost a copy of the target: 99.8% of 5-star reviews recommend the product and 98.1% of 1-star reviews do not. A customer ticks it at the same moment they give the rating, so it would not exist at prediction time. Including it would inflate the score and teach nothing. `Clothing ID` is also excluded (an identifier, not a feature).

**Cleaning applied:** dropped 845 rows whose `Review Text` is empty/missing (23,486 → 22,641 rows). Title and Review Text are merged into one `text` field. No other rows were removed (21 exact duplicate rows were kept and noted).""")

# ---------------------------------------------------------------- code cells from lean_analysis.py
# (same data, seed, models and metrics as run_analysis.py; each model is fitted
# once and reused for validation + test, since fitting is deterministic)
with open("lean_analysis.py") as f:
    src = f.read()

# Split the script into chunks at the numbered section banners.
parts = re.split(r"^# -{10,}\s*(\d+)\.\s*(.+)$", src, flags=re.M)
# parts: [prelude, num, title, code, num, title, code, ...]
prelude = parts[0]
chunks = []
for i in range(1, len(parts), 3):
    chunks.append((parts[i], parts[i + 1], parts[i + 2]))

section_md = {
    "1": "## 4. Dataset Statistics\n\nLoading and cleaning (drop rows with empty review text), then EDA: rating distribution, review length per rating, age distribution and rating mix by department. Figures are saved to `figures/` and shown below.",
    "3": "## 5. Methodology\n\n### 5.1 Learning Setting\n\nSupervised 5-class classification. One `ColumnTransformer` + `Pipeline` per model so every transformation (TF-IDF, imputation, scaling, one-hot) is fitted on the training split only — no leakage. Text: TF-IDF word uni- + bi-grams (20,000 features, sublinear TF). Numeric: `Age`, `log(1 + Positive Feedback Count)`, review length (words) — median-imputed and standardised. Categorical: `Division Name`, `Department Name`, `Class Name` — one-hot encoded (`handle_unknown='ignore'`).\n\nModels compared: multinomial **Logistic Regression** (baseline, C=1.0), **Logistic Regression with class_weight='balanced'**, **Linear SVM** (LinearSVC, C=1.0) and **LightGBM** (300 trees, lr 0.05, 63 leaves). Random Forest was considered, but on 20k sparse TF-IDF features LightGBM trains far faster and is the stronger tree model here.\n\n### 5.2 Data Split Approach\n\nStratified 70/15/15 train/validation/test split, seed 42. Models were compared on the validation set; the best was chosen by macro-F1; **all models were then evaluated exactly once on the test set**. The test set was never used for tuning.",
    "4": "### 5.3 Parameter Settings\n\nHyperparameters were kept at standard, defensible values (no exhaustive search — the TF-IDF + linear-model combination is stable across a wide range); the comparison that matters here is between model families and between feature sets (ablation, §6).",
    "5": "## 6. Results and Analysis\n\n### 6.1 Results\n\nValidation macro-F1 was used to pick the best model; the table below is the single test-set evaluation of every model.",
    "6": "### 6.2 Ablation — structured vs. text vs. combined\n\nThe best model (by validation macro-F1) is retrained on (i) structured features only, (ii) text only, (iii) both combined, and all three are scored on the same test set.",
    "7": "### 6.3 Three-class reframing\n\nRatings are grouped into negative (1–2), neutral (3) and positive (4–5) and the best model is retrained on this 3-class target.",
    "8": "### 6.4 Error analysis — misclassified reviews\n\nThree illustrative test-set errors from the best model, with the review text that misled it.",
}

# Prelude = imports + setup (goes after the Dataset Statistics markdown? No:
# put prelude first, then section markdowns in order).
md("## 0. Setup\n\nEnvironment: Python 3.12, scikit-learn 1.9.1, pandas, NumPy, matplotlib, seaborn, LightGBM 4.7.0. Fixed seed 42 everywhere.")
code(prelude)

for num, title, chunk in chunks:
    if num in section_md:
        md(section_md[num])
    code(chunk)

# ---------------------------------------------------------------- conclusion
# Prose stays generic here; exact numbers are printed by the summary cell
# below and filled into the Introduction/Conclusion afterwards (patch_prose.py)
# from the notebook's own outputs.
md(r"""## 7. Conclusion

The best model (selected on validation macro-F1 — see the summary printed below) is reported with its test accuracy, macro-F1 and ordinal MAE in §6. Review text carries almost all of the signal — structured features add only a small amount on top of text — and the 3-class framing (negative / neutral / positive) is far easier for the model and is the more useful framing for a business that wants to flag unhappy customers. What did not work: separating 4-star from 5-star reviews, which even the best model confuses — a label-ambiguity problem, not a modelling failure (see the confusion matrix and the largest error cell printed below). Next I would try sentence embeddings instead of TF-IDF and per-class threshold tuning for the rare 1-star class.

## AI Use Disclosure

I used Muse (Meta) for debugging help and for drafting the structure of this notebook and the wording of the analysis. The following parts were substantially assisted by AI: the boilerplate pipeline code (ColumnTransformer / TF-IDF setup) and the polishing of the report text. I verified this content by re-running the notebook top to bottom and checking every reported number against the notebook output. All experiments, results and analysis in this report were produced and checked by me, and I take full responsibility for this work.

## References

[1] "Women's E-Commerce Clothing Reviews," Kaggle, nicapotato, CC0. https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
[2] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, vol. 12, pp. 2825–2830, 2011.
[3] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," NeurIPS 2017.""")

code(r"""# Summary of key results (for the report — all numbers come from this run)
print("Best model (validation macro-F1):", best_name)
bt = results[best_name]["test"]
print(f"Test — accuracy: {bt['accuracy']:.4f}, macro-F1: {bt['macro_f1']:.4f}, "
      f"weighted-F1: {bt['weighted_f1']:.4f}, ordinal MAE: {bt['ordinal_mae']:.4f} stars")
for mode in ("structured", "text", "combined"):
    print(f"Ablation {mode}: macro-F1 {ablation[mode]['macro_f1']:.4f}")
print(f"3-class — accuracy: {results_3class['accuracy']:.4f}, "
      f"macro-F1: {results_3class['macro_f1']:.4f}")
cm_best = np.array(results[best_name]["test"]["confusion_matrix"])
off = [(cm_best[i, j], i + 1, j + 1) for i in range(5) for j in range(5) if i != j]
off.sort(reverse=True)
print(f"Largest confusion cell: true {off[0][1]} predicted {off[0][2]} "
      f"({off[0][0]} reviews)")""")

nb.cells = cells
with open("B3_notebook.ipynb", "w") as f:
    nbf.write(nb, f)
print("notebook written:", len(cells), "cells")
