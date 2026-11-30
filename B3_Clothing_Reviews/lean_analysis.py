"""B3 — Women's E-Commerce Clothing Reviews: star-rating prediction.
LEAN version for the notebook: each model is fitted ONCE on the training split
and the same fitted pipeline is evaluated on validation (model selection) and
on the test set (final, one evaluation). Fitting is deterministic given the
fixed seed, so re-fitting would give identical predictions — this just avoids
redundant refits. Same data, same seed (42), same models, same metrics.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
FIG = "figures"
t0 = time.time()

# ---------------------------------------------------------------- 1. Load & clean
df = pd.read_csv("data/womens_clothing_reviews.csv", index_col=0)
n_raw = len(df)
# Spec: drop rows with empty review text (845 rows are NaN in Review Text)
df = df[df["Review Text"].notna()].copy()
n_clean = len(df)
df["text"] = (df["Title"].fillna("") + " " + df["Review Text"].fillna("")).str.strip()
df["review_length"] = df["text"].str.split().str.len()
df["log_pfc"] = np.log1p(df["Positive Feedback Count"])
df["Rating"] = df["Rating"].astype(int)

TEXT_COL = "text"
NUM_COLS = ["Age", "log_pfc", "review_length"]
CAT_COLS = ["Division Name", "Department Name", "Class Name"]
TARGET = "Rating"

# ---------------------------------------------------------------- 2. EDA figures
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10})

# Fig 1 — rating distribution
vc = df["Rating"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(vc.index.astype(str), vc.values, color="#4C72B0")
ax.set_xlabel("Star rating"); ax.set_ylabel("Number of reviews")
ax.set_title("Rating distribution (after cleaning, n=%d)" % n_clean)
for b, v in zip(bars, vc.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 200, f"{v:,}", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/rating_distribution.png", dpi=150); plt.close()

# Fig 2 — review length vs rating (boxplot, y capped at 99th pct for readability)
cap = df["review_length"].quantile(0.99)
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x="Rating", y=df["review_length"].clip(upper=cap), ax=ax, color="#55A868")
ax.set_xlabel("Star rating"); ax.set_ylabel("Review length (words, capped at 99th pct)")
ax.set_title("Review length by star rating")
plt.tight_layout(); plt.savefig(f"{FIG}/review_length_vs_rating.png", dpi=150); plt.close()

# Fig 3 — age distribution
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df["Age"], bins=30, color="#C44E52", edgecolor="white")
ax.set_xlabel("Reviewer age (years)"); ax.set_ylabel("Number of reviews")
ax.set_title("Age distribution (median %d, range %d–%d)" % (df["Age"].median(), df["Age"].min(), df["Age"].max()))
plt.tight_layout(); plt.savefig(f"{FIG}/age_distribution.png", dpi=150); plt.close()

# Fig 4 — ratings by department (stacked shares)
ct = pd.crosstab(df["Department Name"], df["Rating"], normalize="index") * 100
order = df["Department Name"].value_counts().index
ct = ct.reindex(order)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ct.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn",
        edgecolor="white", linewidth=0.5)
ax.set_xlabel("Department"); ax.set_ylabel("Share of reviews (%)")
ax.set_title("Rating mix by department")
ax.legend(title="Stars", ncol=5, fontsize=8, loc="upper center",
          bbox_to_anchor=(0.5, -0.14))
plt.tight_layout(); plt.savefig(f"{FIG}/ratings_by_department.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 3. Split (stratified 70/15/15, seed 42)
X = df[[TEXT_COL] + NUM_COLS + CAT_COLS]
y = df[TARGET]
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)
print("split sizes:", len(X_train), len(X_val), len(X_test))

# ---------------------------------------------------------------- 4. Pipelines
def make_preprocessor(mode="combined"):
    transformers = []
    if mode in ("combined", "text"):
        transformers.append(("tfidf", TfidfVectorizer(
            max_features=20000, ngram_range=(1, 2), min_df=2,
            sublinear_tf=True), TEXT_COL))
    if mode in ("combined", "structured"):
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())]), NUM_COLS))
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS))
    return ColumnTransformer(transformers)

def build(model, mode="combined"):
    return Pipeline([("prep", make_preprocessor(mode)), ("clf", model)])

def ordinal_mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

def evaluate(name, pipe, X_ev, y_ev):
    pred = pipe.predict(X_ev)
    rep = classification_report(y_ev, pred, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_ev, pred)), 4),
        "macro_f1": round(float(f1_score(y_ev, pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_ev, pred, average="weighted")), 4),
        "ordinal_mae": round(ordinal_mae(y_ev, pred), 4),
        "per_class": {str(k): {"precision": round(v["precision"], 4),
                               "recall": round(v["recall"], 4),
                               "f1": round(v["f1-score"], 4),
                               "support": int(v["support"])}
                      for k, v in rep.items() if k.isdigit()},
        "confusion_matrix": confusion_matrix(y_ev, pred).tolist(),
    }

models = {
    "LogReg": LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
    "LogReg_balanced": LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                                          random_state=RANDOM_STATE),
    "LinearSVC": LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_STATE),
    "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                               random_state=RANDOM_STATE, n_jobs=2, verbose=-1),
}
# Fit each model ONCE on the training split; reuse the fitted pipeline for
# validation (selection) and test (single final evaluation).
results = {}
pipes = {}
val_scores = {}
for name, mdl in models.items():
    t = time.time()
    pipe = build(mdl, "combined")
    pipe.fit(X_train, y_train)
    pipes[name] = pipe
    results[name] = {"val": evaluate(name, pipe, X_val, y_val)}
    val_scores[name] = results[name]["val"]["macro_f1"]
    print(f"{name}: val macro-F1={val_scores[name]:.4f}  ({time.time()-t:.0f}s)")

best_name = max(val_scores, key=val_scores.get)
print("best on validation:", best_name)

# ---------------------------------------------------------------- 5. Test evaluation (once, all models)
for name in models:
    results[name]["test"] = evaluate(name, pipes[name], X_test, y_test)
    print(f"{name}: test acc={results[name]['test']['accuracy']:.4f} "
          f"macro-F1={results[name]['test']['macro_f1']:.4f} "
          f"ordMAE={results[name]['test']['ordinal_mae']:.4f}")

# ---------------------------------------------------------------- 6. Ablation with best model
best_model_factory = {
    "LogReg": lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
    "LogReg_balanced": lambda: LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                                                  random_state=RANDOM_STATE),
    "LinearSVC": lambda: LinearSVC(C=1.0, max_iter=3000, random_state=RANDOM_STATE),
    "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63,
                                       random_state=RANDOM_STATE, n_jobs=2, verbose=-1),
}[best_name]
ablation = {}
ablation_pipes = {}
for mode in ("structured", "text", "combined"):
    pipe = build(best_model_factory(), mode)
    pipe.fit(X_train, y_train)
    ablation_pipes[mode] = pipe
    ablation[mode] = evaluate(f"{best_name}-{mode}", pipe, X_test, y_test)
    print(f"ablation {mode}: macro-F1={ablation[mode]['macro_f1']:.4f}")

# Fig 5 — ablation bar chart
fig, ax = plt.subplots(figsize=(6.5, 4))
modes = ["structured", "text", "combined"]
vals = [ablation[m]["macro_f1"] for m in modes]
bars = ax.bar(["Structured only", "Text only", "Combined"], vals,
              color=["#DD8452", "#55A868", "#4C72B0"])
ax.set_ylabel("Macro-F1 (test set)")
ax.set_title(f"Ablation — {best_name} (test set)")
ax.set_ylim(0, max(vals) * 1.15)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/ablation.png", dpi=150); plt.close()

# Fig 6 — confusion matrix (best model, test)
cm = np.array(results[best_name]["test"]["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=[1, 2, 3, 4, 5], yticklabels=[1, 2, 3, 4, 5])
ax.set_xlabel("Predicted rating"); ax.set_ylabel("True rating")
ax.set_title(f"Confusion matrix — {best_name} (test set, n={len(y_test)})")
plt.tight_layout(); plt.savefig(f"{FIG}/confusion_matrix.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 7. 3-class reframing
def to3(r):
    return 0 if r <= 2 else (1 if r == 3 else 2)
y3_train = y_train.map(to3); y3_val = y_val.map(to3); y3_test = y_test.map(to3)
pipe3 = build(best_model_factory(), "combined")
pipe3.fit(X_train, y3_train)
pred3 = pipe3.predict(X_test)
rep3 = classification_report(y3_test, pred3, output_dict=True, zero_division=0)
results_3class = {
    "accuracy": round(float(accuracy_score(y3_test, pred3)), 4),
    "macro_f1": round(float(f1_score(y3_test, pred3, average="macro")), 4),
    "weighted_f1": round(float(f1_score(y3_test, pred3, average="weighted")), 4),
    "per_class": {k: {"precision": round(v["precision"], 4), "recall": round(v["recall"], 4),
                      "f1": round(v["f1-score"], 4), "support": int(v["support"])}
                  for k, v in rep3.items() if k.isdigit()},
    "confusion_matrix": confusion_matrix(y3_test, pred3).tolist(),
}
print("3-class:", results_3class["accuracy"], results_3class["macro_f1"])

# ---------------------------------------------------------------- 8. Misclassified examples (best model, test)
best_pipe = pipes[best_name]  # already fitted on the training split
test_pred = best_pipe.predict(X_test)
test_df = X_test.copy()
test_df["true"] = y_test.values
test_df["pred"] = test_pred
wrong = test_df[test_df["true"] != test_df["pred"]].copy()
# pick 3 illustrative errors: true 5 -> pred 1/2, true 1 -> pred 4/5, true 4 -> pred 5
picks = []
cands = wrong[(wrong["true"] == 5) & (wrong["pred"] <= 2)]
if len(cands): picks.append(("true 5 predicted low", cands.iloc[0]))
cands = wrong[(wrong["true"] == 1) & (wrong["pred"] >= 4)]
if len(cands): picks.append(("true 1 predicted high", cands.iloc[0]))
cands = wrong[(wrong["true"] == 4) & (wrong["pred"] == 5)]
if len(cands): picks.append(("true 4 predicted 5", cands.iloc[0]))
misclassified = []
for label, row in picks:
    misclassified.append({"case": label, "true": int(row["true"]), "pred": int(row["pred"]),
                          "age": int(row["Age"]),
                          "division": str(row["Division Name"]),
                          "department": str(row["Department Name"]),
                          "class": str(row["Class Name"]),
                          "text": str(row["text"])[:600]})
for m in misclassified:
    print(m["case"], "| true", m["true"], "pred", m["pred"], "|", m["text"][:120])

# ---------------------------------------------------------------- 9. Save everything
stats = {
    "n_raw": int(n_raw), "n_clean": int(n_clean), "n_dropped_empty_review_text": int(n_raw - n_clean),
    "rating_counts_clean": {str(k): int(v) for k, v in vc.items()},
    "rating_pct_clean": {str(k): round(float(v / n_clean * 100), 2) for k, v in vc.items()},
    "missing_pct": {c: round(float(df[c].isna().mean() * 100), 2) for c in
                    ["Title", "Review Text", "Division Name", "Department Name", "Class Name"]},
    "age": {"median": float(df["Age"].median()), "mean": round(float(df["Age"].mean()), 1),
            "min": int(df["Age"].min()), "max": int(df["Age"].max())},
    "review_length_words": {"median": float(df["review_length"].median()),
                            "mean": round(float(df["review_length"].mean()), 1)},
    "review_length_median_by_rating": {str(k): float(v) for k, v in
                                       df.groupby("Rating")["review_length"].median().items()},
    "review_length_mean_by_rating": {str(k): round(float(v), 1) for k, v in
                                     df.groupby("Rating")["review_length"].mean().items()},
    "mean_rating_by_department": {str(k): round(float(v), 2) for k, v in
                                  df.groupby("Department Name")["Rating"].mean().items()},
    "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
    "recommended_ind_vs_rating": {
        str(k): {"not_recommended_pct": round(float(v), 1)}
        for k, v in (pd.crosstab(df["Rating"], df["Recommended IND"], normalize="index")[0] * 100).items()},
    "tfidf_features": 20000,
    "best_model": best_name,
    "val_macro_f1": val_scores,
    "models_test": {n: r["test"] for n, r in results.items()},
    "ablation": ablation,
    "three_class": results_3class,
    "misclassified": misclassified,
    "elapsed_min": round((time.time() - t0) / 60, 1),
}
with open("results_metrics.json", "w") as f:
    json.dump(stats, f, indent=2)
print("DONE in", round((time.time() - t0) / 60, 1), "min")
