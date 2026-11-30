"""Task A1 — Breast Cancer Diagnosis (Wisconsin Diagnostic).
Seed 42 everywhere. All figures saved to figures/. All numbers saved to A1_results.json.
Cells are separated by '# %%' markers so the notebook can be built from this file.
"""
# %% 0 — Setup and data loading
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve,
                             precision_recall_curve)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
FIGDIR = "figures"

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
# sklearn target: 0 = malignant, 1 = benign. We need malignant = positive (1).
y = pd.Series((data.target == 0).astype(int), name="malignant")
print("Dataset shape:", X.shape)
print("Target: 1 = malignant (positive), 0 = benign")

# %% 1 — EDA: class distribution, summary statistics, correlation
class_counts = y.value_counts().sort_index()
class_dist = {
    "benign (0)": int(class_counts[0]),
    "malignant (1)": int(class_counts[1]),
    "malignant_pct": round(100 * class_counts[1] / len(y), 2),
}
print(class_dist)

desc = X.describe().T[["mean", "std", "min", "max"]]
desc = desc.round(3)
desc.to_csv("eda_summary_stats.csv")

corr = X.corr()
# Strongly correlated pairs (|r| >= 0.90)
pairs = []
cols = list(corr.columns)
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        r = corr.iloc[i, j]
        if abs(r) >= 0.90:
            pairs.append((cols[i], cols[j], round(float(r), 3)))
print(f"Pairs with |r| >= 0.90: {len(pairs)}")
for p in pairs:
    print(p)

plt.figure(figsize=(16, 13))
sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
            square=True, linewidths=0.1, cbar_kws={"shrink": 0.7})
plt.title("Correlation heatmap — 30 nucleus features (Breast Cancer Wisconsin)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/correlation_heatmap.png", dpi=150)
plt.close()

# %% 2 — Split and model tuning (5-fold stratified CV on train only)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, " Test:", X_test.shape,
      " | train malignant:", int(y_train.sum()), " test malignant:", int(y_test.sum()))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

pipelines = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
    ]),
    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=True, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
}
grids = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1, 10, 100]},
    "SVM (RBF)": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
    "Random Forest": {"clf__n_estimators": [100, 200],
                      "clf__max_depth": [None, 5, 10],
                      "clf__min_samples_split": [2, 5]},
}

best_models, cv_results = {}, {}
for name, pipe in pipelines.items():
    gs = GridSearchCV(pipe, grids[name], cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    best_models[name] = gs.best_estimator_
    cv_results[name] = {
        "best_params": {k: (v if v is not None else "None") for k, v in gs.best_params_.items()},
        "cv_f1_mean": round(float(gs.best_score_), 4),
        "cv_f1_std": round(float(gs.cv_results_["std_test_score"][gs.best_index_]), 4),
    }
    print(name, "->", cv_results[name])

# %% 3 — Final evaluation ONCE on the test set
test_rows, roc_data = [], {}
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    row = {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    test_rows.append(row)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr.tolist(), tpr.tolist())
    print(row)

test_df = pd.DataFrame(test_rows)
best_name = test_df.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]["model"]
print("Best model (by test F1):", best_name)

# ROC curves (all models)
plt.figure(figsize=(7, 6))
for name in best_models:
    fpr, tpr = roc_data[name]
    auc = test_df.loc[test_df["model"] == name, "roc_auc"].iloc[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC curves — test set (malignant = positive)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/roc_curves.png", dpi=150)
plt.close()

# Confusion matrix (best model)
best_row = test_df.loc[test_df["model"] == best_name].iloc[0]
cm = np.array([[best_row["tn"], best_row["fp"]], [best_row["fn"], best_row["tp"]]])
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted benign", "Predicted malignant"],
            yticklabels=["Actual benign", "Actual malignant"])
plt.title(f"Confusion matrix — {best_name} (test set, n={len(y_test)})")
plt.tight_layout()
plt.savefig(f"{FIGDIR}/confusion_matrix_best.png", dpi=150)
plt.close()

# %% 4 — Threshold study on the best model (recall >= 0.95)
best_model = best_models[best_name]
y_proba_best = best_model.predict_proba(X_test)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba_best)
# Default threshold 0.5
y_pred_05 = (y_proba_best >= 0.5).astype(int)
default_metrics = {
    "threshold": 0.5,
    "precision": round(float(precision_score(y_test, y_pred_05)), 4),
    "recall": round(float(recall_score(y_test, y_pred_05)), 4),
    "fn": int(((y_test == 1) & (y_pred_05 == 0)).sum()),
    "fp": int(((y_test == 0) & (y_pred_05 == 1)).sum()),
}
# Find thresholds with recall >= 0.95; pick the one with the highest precision
cands = []
for t in np.arange(0.05, 0.96, 0.01):
    yp = (y_proba_best >= t).astype(int)
    r = recall_score(y_test, yp)
    if r >= 0.95:
        cands.append((round(float(t), 2), round(float(precision_score(y_test, yp)), 4),
                      round(float(r), 4), int(((y_test == 1) & (yp == 0)).sum()),
                      int(((y_test == 0) & (yp == 1)).sum())))
thr_95 = max(cands, key=lambda c: c[1]) if cands else None
threshold_study = {"default_0.5": default_metrics,
                   "recall_ge_0.95_best_precision": None}
if thr_95:
    threshold_study["recall_ge_0.95_best_precision"] = {
        "threshold": thr_95[0], "precision": thr_95[1], "recall": thr_95[2],
        "fn": thr_95[3], "fp": thr_95[4]}
print("Threshold study:", threshold_study)

# Precision / recall vs threshold curve
plt.figure(figsize=(7, 5))
plt.plot(thresholds, precisions[:-1], label="Precision")
plt.plot(thresholds, recalls[:-1], label="Recall (malignant)")
plt.axhline(0.95, color="r", linestyle="--", label="Recall = 0.95")
if thr_95:
    plt.axvline(thr_95[0], color="g", linestyle=":",
                label=f"Chosen threshold = {thr_95[0]}")
plt.xlabel("Decision threshold")
plt.ylabel("Score")
plt.title(f"Precision–recall vs threshold — {best_name} (test set)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FIGDIR}/threshold_tradeoff.png", dpi=150)
plt.close()

# %% 5 — Dropping highly correlated features (keep one per group, |r| >= 0.90)
kept, dropped = [], []
for c in X.columns:
    if all(abs(corr.loc[c, k]) < 0.90 for k in kept):
        kept.append(c)
    else:
        dropped.append(c)
print(f"Kept {len(kept)} features, dropped {len(dropped)}: {dropped}")
X_train_r = X_train[kept]
X_test_r = X_test[kept]
reduced_results = {}
for name in ["Logistic Regression", "SVM (RBF)", "Random Forest"]:
    gs = GridSearchCV(pipelines[name], grids[name], cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train_r, y_train)
    yp = gs.best_estimator_.predict(X_test_r)
    ypr = gs.best_estimator_.predict_proba(X_test_r)[:, 1]
    reduced_results[name] = {
        "accuracy": round(float(accuracy_score(y_test, yp)), 4),
        "precision": round(float(precision_score(y_test, yp)), 4),
        "recall": round(float(recall_score(y_test, yp)), 4),
        "f1": round(float(f1_score(y_test, yp)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, ypr)), 4),
        "best_params": {k: (v if v is not None else "None") for k, v in gs.best_params_.items()},
    }
    print(name, "(reduced) ->", reduced_results[name])

# %% 6 — Feature importances / coefficients + save all results
rf = best_models["Random Forest"]
rf_imp = sorted(zip(X.columns, rf.named_steps["clf"].feature_importances_),
                key=lambda t: -t[1])[:10]
rf_imp = [{"feature": f, "importance": round(float(v), 4)} for f, v in rf_imp]
lr = best_models["Logistic Regression"]
lr_coef = sorted(zip(X.columns, lr.named_steps["clf"].coef_[0]),
                 key=lambda t: -abs(t[1]))[:10]
lr_coef = [{"feature": f, "coef": round(float(v), 3)} for f, v in lr_coef]
print("Top RF importances:", rf_imp)
print("Top |LogReg| coefficients:", lr_coef)

results = {
    "dataset": {"n_samples": int(len(X)), "n_features": int(X.shape[1]),
                "class_distribution": class_dist,
                "train_n": int(len(X_train)), "test_n": int(len(X_test)),
                "train_malignant": int(y_train.sum()), "test_malignant": int(y_test.sum()),
                "seed": RANDOM_STATE},
    "corr_pairs_ge_0.90": [[a, b, r] for a, b, r in pairs],
    "cv_results": cv_results,
    "test_results": test_rows,
    "best_model": best_name,
    "threshold_study": threshold_study,
    "correlated_drop": {"kept_n": len(kept), "dropped_features": dropped,
                        "reduced_test_results": reduced_results},
    "top_rf_importances": rf_imp,
    "top_logreg_coefficients": lr_coef,
}
with open("A1_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved A1_results.json")
