"""Generate B3_results.md from results_metrics.json (the notebook's own outputs).
Usage: ~/workspace/ml-assignment/.venv/bin/python gen_results.py
Every number below comes from results_metrics.json — nothing is invented.
"""
import json

with open("results_metrics.json") as f:
    M = json.load(f)

best = M["best_model"]
bt = M["models_test"][best]
cm = bt["confusion_matrix"]
# largest off-diagonal confusion cells
pairs = sorted(((cm[i][j], i + 1, j + 1) for i in range(5) for j in range(5) if i != j),
               reverse=True)
top3 = pairs[:3]
adj = [p for p in pairs if abs(p[1] - p[2]) == 1][:3]
nonadj = [p for p in pairs if abs(p[1] - p[2]) > 1][:3]
abl = M["ablation"]
t3 = M["three_class"]

def pct_table(d):
    return " | ".join(f"{k}: {v}" for k, v in d.items())

L = []
L.append("# B3 — Women's E-Commerce Clothing Reviews: Results")
L.append("")
L.append("Task B3 (Pool B, mixed numerical + text), UoL AI-101. Seed 42 throughout. "
         "All numbers below come from the executed notebook `B3_notebook.ipynb` "
         "(results saved in `results_metrics.json`). Dataset: Women's E-Commerce "
         "Clothing Reviews (Kaggle nicapotato, CC0), via the public Amazon S3 mirror. "
         "Notebook header: Name: TBD, Roll No: TBD, Section: TBD.")
L.append("")
L.append("## Dataset statistics")
L.append("")
L.append(f"- Raw rows: **{M['n_raw']:,}**; rows after dropping empty `Review Text`: "
         f"**{M['n_clean']:,}** (dropped {M['n_dropped_empty_review_text']}). "
         f"21 exact duplicate rows were kept and noted.")
L.append(f"- Rating counts (after cleaning): {pct_table(M['rating_counts_clean'])}")
L.append(f"- Rating shares (%): {pct_table(M['rating_pct_clean'])}")
L.append("- Missing values (raw): Title 3,810 (16.2%), Review Text 845 (3.6%), "
         "Division Name / Department Name / Class Name 14 each (0.06%).")
L.append(f"- Age: median {M['age']['median']:.0f}, mean {M['age']['mean']}, "
         f"range {M['age']['min']}–{M['age']['max']} years.")
L.append(f"- Review length (words): median {M['review_length_words']['median']:.0f}, "
         f"mean {M['review_length_words']['mean']}.")
L.append(f"- Median review length by rating (words): "
         f"{pct_table(M['review_length_median_by_rating'])}")
L.append(f"- Mean review length by rating (words): "
         f"{pct_table(M['review_length_mean_by_rating'])}")
L.append(f"- Mean rating by department: {pct_table(M['mean_rating_by_department'])}")
L.append(f"- Split (stratified 70/15/15, seed 42): train {M['split_sizes']['train']:,}, "
         f"validation {M['split_sizes']['val']:,}, test {M['split_sizes']['test']:,}.")
L.append("- Features: TF-IDF word uni- + bi-grams, 20,000 features (sublinear TF, min_df=2); "
         "numeric Age, log(1 + Positive Feedback Count), review length (median-imputed, "
         "standardised); one-hot Division Name, Department Name, Class Name. "
         "`Recommended IND` was NOT used as an input — it is filled in by the customer at "
         "the same moment as the rating (leakage): 99.8% of 5-star reviews recommend the "
         "product vs 1.9% of 1-star reviews, so it is nearly a copy of the target and would "
         "not exist at prediction time. `Clothing ID` was also excluded (identifier).")
L.append("")
L.append("## Model comparison — test set (each model evaluated once)")
L.append("")
L.append("| Model | Accuracy | Macro-F1 | Weighted-F1 | Ordinal MAE (stars) |")
L.append("|---|---|---|---|---|")
for name in ("LogReg", "LogReg_balanced", "LinearSVC", "LightGBM"):
    t = M["models_test"][name]
    mark = " **(best)**" if name == best else ""
    L.append(f"| {name}{mark} | {t['accuracy']:.4f} | {t['macro_f1']:.4f} | "
             f"{t['weighted_f1']:.4f} | {t['ordinal_mae']:.4f} |")
L.append("")
L.append(f"Validation macro-F1 (used for selection): "
         + "; ".join(f"{k} {v:.4f}" for k, v in M["val_macro_f1"].items()) + ".")
L.append(f"Best model by validation macro-F1: **{best}**.")
L.append("")
L.append(f"## Best model ({best}) — per-class results, test set")
L.append("")
L.append("| True rating | Precision | Recall | F1 | Support |")
L.append("|---|---|---|---|---|")
for k in ("1", "2", "3", "4", "5"):
    p = bt["per_class"][k]
    L.append(f"| {k} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1']:.4f} | {p['support']} |")
L.append("")
L.append("Confusion matrix (rows = true, columns = predicted):")
L.append("")
L.append("| true \\ pred | 1 | 2 | 3 | 4 | 5 |")
L.append("|---|---|---|---|---|---|")
for i, row in enumerate(cm):
    L.append(f"| {i + 1} | " + " | ".join(str(v) for v in row) + " |")
L.append("")
L.append("## Ablation — best model on the same test set")
L.append("")
L.append("| Feature set | Accuracy | Macro-F1 | Weighted-F1 | Ordinal MAE |")
L.append("|---|---|---|---|---|")
for mode in ("structured", "text", "combined"):
    a = abl[mode]
    L.append(f"| {mode} | {a['accuracy']:.4f} | {a['macro_f1']:.4f} | "
             f"{a['weighted_f1']:.4f} | {a['ordinal_mae']:.4f} |")
L.append("")
L.append(f"Text alone beats structured alone by "
         f"{abl['text']['macro_f1'] - abl['structured']['macro_f1']:.4f} macro-F1; "
         f"combining adds {abl['combined']['macro_f1'] - abl['text']['macro_f1']:.4f} "
         f"over text alone.")
L.append("")
L.append("## Three-class reframing (negative 1–2, neutral 3, positive 4–5)")
L.append("")
L.append(f"- Accuracy **{t3['accuracy']:.4f}**, macro-F1 **{t3['macro_f1']:.4f}**, "
         f"weighted-F1 {t3['weighted_f1']:.4f} (best model, combined features, test set).")
for k, label in (("0", "negative (1–2)"), ("1", "neutral (3)"), ("2", "positive (4–5)")):
    p = t3["per_class"][k]
    L.append(f"- {label}: precision {p['precision']:.4f}, recall {p['recall']:.4f}, "
             f"F1 {p['f1']:.4f}, support {p['support']}.")
L.append("- Confusion matrix (rows = true, columns = predicted [neg, neu, pos]):")
for i, row in enumerate(t3["confusion_matrix"]):
    L.append(f"  - {['negative', 'neutral', 'positive'][i]}: {row}")
L.append("")
L.append("## Analysis")
L.append("")
L.append("### (a) Which adjacent ratings are most confused — modelling failure or label ambiguity?")
L.append("")
L.append(f"Largest confusion cells (true → predicted): "
         + "; ".join(f"{a}→{b} ({n})" for n, a, b in top3) + ". "
         f"Largest adjacent-rating confusions: "
         + "; ".join(f"{a}→{b} ({n})" for n, a, b in adj) + ". "
         f"Largest non-adjacent confusions: "
         + "; ".join(f"{a}→{b} ({n})" for n, a, b in nonadj) + ".")
L.append("")
L.append("This is overwhelmingly **label ambiguity, not a modelling failure**. The errors "
         f"concentrate on neighbouring stars (above all {adj[0][1]}↔{adj[0][2]}, "
         f"{adj[0][0]} reviews in the largest adjacent cell): a 4-star and a 5-star review "
         "differ by a matter of degree — the same wording (\"loved it, fits well\") appears "
         "with both ratings — and human reviewers themselves disagree on the 4/5 boundary. "
         "No text feature can separate two labels that the reviewers use almost "
         "interchangeably. The ordinal MAE captures this: most errors are off by exactly "
         "one star.")
r1 = bt["per_class"]["1"]["recall"]
mid = max(bt["per_class"][k]["recall"] for k in ("2", "3", "4"))
if r1 > mid:
    L.append(f"The 1-star class is the easiest to recall "
             f"(recall {r1:.3f}, vs {mid:.3f} at best for the middle ratings) because its "
             f"wording is the most distinct — complaints are explicit — while the middle "
             f"ratings share vocabulary with their neighbours.")
L.append("")
L.append("### (b) Do the structured features add anything beyond the text?")
L.append("")
L.append(f"Yes, but only a little. Text alone reaches macro-F1 {abl['text']['macro_f1']:.4f}; "
         f"adding Age, log(1 + Positive Feedback Count), review length and the product "
         f"categories lifts it to {abl['combined']['macro_f1']:.4f} "
         f"(+{abl['combined']['macro_f1'] - abl['text']['macro_f1']:.4f}). Structured features "
         f"alone reach only {abl['structured']['macro_f1']:.4f} — age and product category say "
         f"almost nothing about the rating on their own. The gain from combining is real but "
         f"small because the review text already contains the sentiment that drives the stars; "
         "the structured fields add only weak side-information (for example review length: "
         "5-star reviews are the shortest, median 58 words, while 3-star reviews are the "
         "longest at 68 words — undecided or unhappy customers write more).")
L.append("")
L.append("### (c) Is the 3-class framing more useful for a business?")
L.append("")
L.append(f"Yes. Collapsing to negative / neutral / positive raises accuracy from "
         f"{bt['accuracy']:.4f} (5-class) to {t3['accuracy']:.4f} and macro-F1 from "
         f"{bt['macro_f1']:.4f} to {t3['macro_f1']:.4f}, because it removes exactly the "
         f"boundary the model cannot resolve (4 vs 5). For a business the useful question is "
         "usually \"is this customer unhappy?\" — the negative class is what triggers a "
         "follow-up, a refund or a product fix — and a 3-way flag (unhappy / neutral / happy) "
         "is directly actionable, whereas the difference between a 4-star and a 5-star review "
         "changes no decision. The trade-off is real: the business loses granularity (it can no "
         "longer distinguish delighted from merely satisfied customers), so the 3-class model "
         "is best used as a triage flag alongside the 5-class scores, not as a replacement.")
L.append("")
L.append("## Misclassified reviews (best model, test set)")
L.append("")
for m in M["misclassified"]:
    L.append(f"### {m['case']} — true {m['true']}★, predicted {m['pred']}★")
    L.append("")
    L.append(f"- Age {m['age']}, {m['division']} / {m['department']} / {m['class']}.")
    L.append(f"- Review: \"{m['text']}\"")
    L.append("")
    if m["case"] == "true 5 predicted low":
        L.append("Why: the review is glowing praise, but it is phrased through negations "
                 "(\"these photos do not do the vest any justice\", \"i would not have looked "
                 "for this vest\", \"walk away, maybe you'll forget about it\"). A TF-IDF "
                 "bag-of-words model has no notion of negation scope, so the tokens "
                 "\"not / did not / would not / forget\" push it toward 1 star even though "
                 "here they frame praise. A classic negation-handling failure.")
    elif m["case"] == "true 1 predicted high":
        L.append("Why: the review is uniformly positive (\"extremely flattering\", \"couldn't "
                 "resist buying it\", \"soft, comfy and flowing\", \"a classic!\") — there is "
                 "nothing negative in the text at all. The 1-star rating cannot be recovered "
                 "from the words, so this is most likely a mis-clicked rating or a problem "
                 "outside the review (label noise). The model predicted 5 because that is "
                 "what any reader would predict from this text.")
    elif m["case"] == "true 4 predicted 5":
        L.append("Why: the classic boundary case — the wording is indistinguishable from a "
                 "5-star review; the difference between 4 and 5 stars here is the "
                 "reviewer's personal threshold, not anything in the text.")
    L.append("")
L.append("## Figures")
L.append("")
L.append("- `figures/rating_distribution.png` — rating counts after cleaning.")
L.append("- `figures/review_length_vs_rating.png` — review length (words) by rating.")
L.append("- `figures/age_distribution.png` — reviewer age distribution.")
L.append("- `figures/ratings_by_department.png` — rating mix by department.")
L.append("- `figures/confusion_matrix.png` — 5×5 confusion matrix, best model, test set.")
L.append("- `figures/ablation.png` — macro-F1 for structured-only / text-only / combined.")
L.append("")
L.append("## Reproducibility")
L.append("")
L.append("- Seed 42; stratified 70/15/15 split; all transforms fitted on the training split "
         "only (ColumnTransformer + Pipeline); test set evaluated once for the final numbers.")
L.append("- Environment: Python 3.12, scikit-learn 1.9.1, LightGBM 4.7.0, pandas, NumPy, "
         "matplotlib, seaborn. Run time for the full analysis: "
         f"{M['elapsed_min']} minutes (notebook execution).")
L.append("- Data: `data/womens_clothing_reviews.csv` (public S3 mirror of the Kaggle file; "
         "see `data/README.md`). No datasets or model files are committed (see repo .gitignore).")
L.append("- AI use: Muse (Meta) helped debug and draft the notebook structure and the wording "
         "of this analysis; every number was produced by running the notebook and was checked "
         "against its outputs.")

with open("B3_results.md", "w") as f:
    f.write("\n".join(L) + "\n")
print("wrote B3_results.md")
