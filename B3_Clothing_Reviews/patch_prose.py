"""Fill the Introduction/Conclusion prose of the EXECUTED B3 notebook with the
real numbers from its own outputs (results_metrics.json). Only markdown cells
are touched; code cells and their outputs are left exactly as executed.
Usage: ~/workspace/ml-assignment/.venv/bin/python patch_prose.py
"""
import json

import nbformat as nbf

with open("results_metrics.json") as f:
    M = json.load(f)

best = M["best_model"]
bt = M["models_test"][best]
cm = bt["confusion_matrix"]
pairs = sorted(((cm[i][j], i + 1, j + 1) for i in range(5) for j in range(5) if i != j),
               reverse=True)
top = pairs[0]

nb = nbf.read("B3_notebook.ipynb", as_version=4)
n_patched = 0
for cell in nb.cells:
    if cell.cell_type != "markdown":
        continue
    src = cell.source
    if src.startswith("# B3 — Predicting Star Ratings"):
        old = ("The best model is selected on validation macro-F1 and reported in §6; "
               "the headline finding is that the review text carries almost all of the "
               "signal, while the structured features add only a little on top.")
        new = (f"The best model is **{best}** (test macro-F1 **{bt['macro_f1']}**, "
               f"accuracy {bt['accuracy']}); the headline finding is that the review text "
               f"carries almost all of the signal — structured features alone reach only "
               f"**{M['ablation']['structured']['macro_f1']}** macro-F1, while text alone "
               f"reaches **{M['ablation']['text']['macro_f1']}**.")
        assert old in src, "intro sentence not found"
        cell.source = src.replace(old, new)
        n_patched += 1
    elif src.startswith("## 7. Conclusion"):
        old = ("The best model (selected on validation macro-F1 — see the summary printed below) "
               "is reported with its test accuracy, macro-F1 and ordinal MAE in §6. Review text "
               "carries almost all of the signal — structured features add only a small amount on "
               "top of text — and the 3-class framing (negative / neutral / positive) is far easier "
               "for the model and is the more useful framing for a business that wants to flag "
               "unhappy customers. What did not work: separating 4-star from 5-star reviews, which "
               "even the best model confuses — a label-ambiguity problem, not a modelling failure "
               "(see the confusion matrix and the largest error cell printed below). Next I would try "
               "sentence embeddings instead of TF-IDF and per-class threshold tuning for the rare "
               "1-star class.")
        new = (f"The best model is **{best}** (test accuracy {bt['accuracy']}, macro-F1 "
               f"{bt['macro_f1']}, ordinal MAE {bt['ordinal_mae']} stars). Review text carries "
               f"almost all of the signal — structured features add only a small amount on top of "
               f"text — and the 3-class framing (negative / neutral / positive) is far easier for "
               f"the model (accuracy {M['three_class']['accuracy']}, macro-F1 "
               f"{M['three_class']['macro_f1']}) and is the more useful framing for a business "
               f"that wants to flag unhappy customers. What did not work: separating 4-star from "
               f"5-star reviews, which even the best model confuses (the largest single error cell "
               f"is true {top[1]} predicted {top[2]}, {top[0]} reviews) — a label-ambiguity "
               f"problem, not a modelling failure. Next I would try sentence embeddings instead of "
               f"TF-IDF and per-class threshold tuning for the rare 1-star class.")
        assert old in src, "conclusion paragraph not found"
        cell.source = src.replace(old, new)
        n_patched += 1

nbf.write(nb, "B3_notebook.ipynb")
print(f"patched {n_patched} markdown cells")
