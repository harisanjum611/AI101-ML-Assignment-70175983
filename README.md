# AI-101 Machine Learning Assignment — Three Data Modalities

**Student:** Haris Anjum | **Roll No:** 70175982 | **Section:** B
**Course:** Introduction to Artificial Intelligence (AI-101), Fall 2026
**Instructor:** Dr. Muhammad Awais, Department of Intelligent Systems, The University of Lahore

## Graded tasks (one per pool)

| Pool | Task | Folder | Notebook | Report |
|---|---|---|---|---|
| A — Numerical | A1 Breast Cancer Diagnosis | `A1_Breast_Cancer/` | `A1_notebook.ipynb` | `report/70175982_A1_Report.pdf` |
| B — Mixed (numerical + text) | B3 Clothing Review Star Ratings | `B3_Clothing_Reviews/` | `B3_notebook.ipynb` | `report/70175982_B3_Report.pdf` |
| C — Sequence-to-sequence | C1 English→Urdu Translation | `C1_English_Urdu/` | `C1_notebook.ipynb` | `report/70175982_C1_Report.pdf` |

## How to run

1. Python 3.11+; create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Download each dataset as described in the `data/README.md` inside each task folder
   (datasets and model files over 50 MB are not committed).
3. Open the notebook for a task and run it top to bottom (Kernel → Restart & Run All).
   Every notebook is saved executed, with all outputs. Random seed 42 is fixed
   everywhere (NumPy, scikit-learn, PyTorch).

## Results (test set, from the executed notebooks)

| Task | Best model | Primary metric |
|---|---|---|
| A1 | Random Forest | F1 (malignant) 0.9630, ROC-AUC 0.9950 |
| B3 | Logistic Regression (class-weighted) | Macro-F1 0.4871, ordinal MAE 0.45 stars |
| C1 | MarianMT opus-mt-en-ur (pretrained) | sacreBLEU 24.17, chrF 44.61 (own GRU: BLEU 0.28) |

## Repository layout

```
AI101-ML-Assignment-70175982/
├── README.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── .gitignore
├── A1_Breast_Cancer/
│   ├── A1_notebook.ipynb        <- executed notebook
│   ├── A1_results.md / .json    <- numbers used in the report
│   ├── figures/
│   ├── data/README.md
│   └── report/70175982_A1_Report.pdf
├── B3_Clothing_Reviews/         <- same layout
└── C1_English_Urdu/             <- same layout
```

## AI use

See `AI_DISCLOSURE.md`. Generative AI (Muse) was used for debugging help,
boilerplate code and polishing report wording, as allowed by the assignment
with disclosure. All experiments, results and analysis were produced by
running the code in these notebooks and checked by the student, who takes
full responsibility for the work.
