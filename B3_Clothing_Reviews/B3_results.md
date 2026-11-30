# B3 — Women's E-Commerce Clothing Reviews: Results

Task B3 (Pool B, mixed numerical + text), UoL AI-101. Seed 42 throughout. All numbers below come from the executed notebook `B3_notebook.ipynb` (results saved in `results_metrics.json`). Dataset: Women's E-Commerce Clothing Reviews (Kaggle nicapotato, CC0), via the public Amazon S3 mirror. Notebook header: Name: Haris Anjum, Roll No: 70175983, Section: B.

## Dataset statistics

- Raw rows: **23,486**; rows after dropping empty `Review Text`: **22,641** (dropped 845). 21 exact duplicate rows were kept and noted.
- Rating counts (after cleaning): 1: 821 | 2: 1549 | 3: 2823 | 4: 4908 | 5: 12540
- Rating shares (%): 1: 3.63 | 2: 6.84 | 3: 12.47 | 4: 21.68 | 5: 55.39
- Missing values (raw): Title 3,810 (16.2%), Review Text 845 (3.6%), Division Name / Department Name / Class Name 14 each (0.06%).
- Age: median 41, mean 43.3, range 18–99 years.
- Review length (words): median 62, mean 63.1.
- Median review length by rating (words): 1: 60.0 | 2: 65.0 | 3: 68.0 | 4: 67.0 | 5: 58.0
- Mean review length by rating (words): 1: 61.4 | 2: 65.3 | 3: 67.6 | 4: 66.5 | 5: 60.6
- Mean rating by department: Bottoms: 4.28 | Dresses: 4.14 | Intimate: 4.27 | Jackets: 4.25 | Tops: 4.16 | Trend: 3.84
- Split (stratified 70/15/15, seed 42): train 15,848, validation 3,396, test 3,397.
- Features: TF-IDF word uni- + bi-grams, 20,000 features (sublinear TF, min_df=2); numeric Age, log(1 + Positive Feedback Count), review length (median-imputed, standardised); one-hot Division Name, Department Name, Class Name. `Recommended IND` was NOT used as an input — it is filled in by the customer at the same moment as the rating (leakage): 99.8% of 5-star reviews recommend the product vs 1.9% of 1-star reviews, so it is nearly a copy of the target and would not exist at prediction time. `Clothing ID` was also excluded (identifier).

## Model comparison — test set (each model evaluated once)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Ordinal MAE (stars) |
|---|---|---|---|---|
| LogReg | 0.6515 | 0.4040 | 0.6169 | 0.4557 |
| LogReg_balanced **(best)** | 0.6347 | 0.4871 | 0.6443 | 0.4501 |
| LinearSVC | 0.6470 | 0.4352 | 0.6267 | 0.4507 |
| LightGBM | 0.6470 | 0.4182 | 0.6194 | 0.4545 |

Validation macro-F1 (used for selection): LogReg 0.4124; LogReg_balanced 0.4936; LinearSVC 0.4483; LightGBM 0.4219.
Best model by validation macro-F1: **LogReg_balanced**.

## Best model (LogReg_balanced) — per-class results, test set

| True rating | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 1 | 0.3602 | 0.4715 | 0.4085 | 123 |
| 2 | 0.3020 | 0.3319 | 0.3162 | 232 |
| 3 | 0.4065 | 0.4458 | 0.4252 | 424 |
| 4 | 0.4481 | 0.4858 | 0.4661 | 737 |
| 5 | 0.8585 | 0.7836 | 0.8193 | 1881 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 1 | 58 | 38 | 26 | 0 | 1 |
| 2 | 39 | 77 | 94 | 18 | 4 |
| 3 | 39 | 88 | 189 | 86 | 22 |
| 4 | 10 | 35 | 118 | 358 | 216 |
| 5 | 15 | 17 | 38 | 337 | 1474 |

## Ablation — best model on the same test set

| Feature set | Accuracy | Macro-F1 | Weighted-F1 | Ordinal MAE |
|---|---|---|---|---|
| structured | 0.2800 | 0.2023 | 0.3207 | 1.4754 |
| text | 0.6332 | 0.4850 | 0.6432 | 0.4480 |
| combined | 0.6347 | 0.4871 | 0.6443 | 0.4501 |

Text alone beats structured alone by 0.2827 macro-F1; combining adds 0.0021 over text alone.

## Three-class reframing (negative 1–2, neutral 3, positive 4–5)

- Accuracy **0.8219**, macro-F1 **0.6600**, weighted-F1 0.8345 (best model, combined features, test set).
- negative (1–2): precision 0.5398, recall 0.6113, F1 0.5733, support 355.
- neutral (3): precision 0.4152, recall 0.5660, F1 0.4790, support 424.
- positive (4–5): precision 0.9661, recall 0.8919, F1 0.9275, support 2618.
- Confusion matrix (rows = true, columns = predicted [neg, neu, pos]):
  - negative: [217, 122, 16]
  - neutral: [118, 240, 66]
  - positive: [67, 216, 2335]

## Analysis

### (a) Which adjacent ratings are most confused — modelling failure or label ambiguity?

Largest confusion cells (true → predicted): 5→4 (337); 4→5 (216); 4→3 (118). Largest adjacent-rating confusions: 5→4 (337); 4→5 (216); 4→3 (118). Largest non-adjacent confusions: 3→1 (39); 5→3 (38); 4→2 (35).

This is overwhelmingly **label ambiguity, not a modelling failure**. The errors concentrate on neighbouring stars (above all 5↔4, 337 reviews in the largest adjacent cell): a 4-star and a 5-star review differ by a matter of degree — the same wording ("loved it, fits well") appears with both ratings — and human reviewers themselves disagree on the 4/5 boundary. No text feature can separate two labels that the reviewers use almost interchangeably. The ordinal MAE captures this: most errors are off by exactly one star.

### (b) Do the structured features add anything beyond the text?

Yes, but only a little. Text alone reaches macro-F1 0.4850; adding Age, log(1 + Positive Feedback Count), review length and the product categories lifts it to 0.4871 (+0.0021). Structured features alone reach only 0.2023 — age and product category say almost nothing about the rating on their own. The gain from combining is real but small because the review text already contains the sentiment that drives the stars; the structured fields add only weak side-information (for example review length: 5-star reviews are the shortest, median 58 words, while 3-star reviews are the longest at 68 words — undecided or unhappy customers write more).

### (c) Is the 3-class framing more useful for a business?

Yes. Collapsing to negative / neutral / positive raises accuracy from 0.6347 (5-class) to 0.8219 and macro-F1 from 0.4871 to 0.6600, because it removes exactly the boundary the model cannot resolve (4 vs 5). For a business the useful question is usually "is this customer unhappy?" — the negative class is what triggers a follow-up, a refund or a product fix — and a 3-way flag (unhappy / neutral / happy) is directly actionable, whereas the difference between a 4-star and a 5-star review changes no decision. The trade-off is real: the business loses granularity (it can no longer distinguish delighted from merely satisfied customers), so the 3-class model is best used as a triage flag alongside the 5-class scores, not as a replacement.

## Misclassified reviews (best model, test set)

### true 5 predicted low — true 5★, predicted 1★

- Age 35, General Petite / Tops / Sweaters.
- Review: "So cute These photos do not do the vest any justice. i randomly saw this in the sale section at my local retailer. tried it on and it was super cute, but i did the whole "walk away, maybe you'll forget about it" thing. that did not happen. i ran back to retailer on my lunch break the next day, and thank goodness, there was still one left in my size. it actually drapes in a flattering way, and it looks polished. it's so versatile. i would not have looked for this vest based on these photos, but i'm telling y"

Why: the review is glowing praise, but it is phrased through negations ("these photos do not do the vest any justice", "i would not have looked for this vest", "walk away, maybe you'll forget about it"). A TF-IDF bag-of-words model has no notion of negation scope, so the tokens "not / did not / would not / forget" push it toward 1 star even though here they frame praise. A classic negation-handling failure.

### true 1 predicted high — true 1★, predicted 5★

- Age 68, General Petite / Dresses / Dresses.
- Review: "This is an extremely flattering dress. i couldn't resist buying it, even though i didn't come into the store looking for a dressier dress, which i feel this is. once i tried it on, i had to purchase it. its one of those things that i know i won't regret because at some point, an occasion will show up that i'll wear it to. its soft, comfy and flowing and accentuates the body's curves without being too tight or clingy. its a classic!"

Why: the review is uniformly positive ("extremely flattering", "couldn't resist buying it", "soft, comfy and flowing", "a classic!") — there is nothing negative in the text at all. The 1-star rating cannot be recovered from the words, so this is most likely a mis-clicked rating or a problem outside the review (label noise). The model predicted 5 because that is what any reader would predict from this text.

### true 4 predicted 5 — true 4★, predicted 5★

- Age 56, General / Dresses / Dresses.
- Review: "I'm over 50 and over 150 lbs and love this dress! The large is perfect for me and is just my style - not too baggy but just shapely enough to where to the office with or without leggings, as the fall approaches. i bought the blue; the color is rich and saturated. the material is soft and all around comfortable, which is my number one factor in buying clothes. love its versatility too, since a jacket and scarf can dress it up. shoes also dress up or dress down the dress. all in all a bargain."

Why: the classic boundary case — the wording is indistinguishable from a 5-star review; the difference between 4 and 5 stars here is the reviewer's personal threshold, not anything in the text.

## Figures

- `figures/rating_distribution.png` — rating counts after cleaning.
- `figures/review_length_vs_rating.png` — review length (words) by rating.
- `figures/age_distribution.png` — reviewer age distribution.
- `figures/ratings_by_department.png` — rating mix by department.
- `figures/confusion_matrix.png` — 5×5 confusion matrix, best model, test set.
- `figures/ablation.png` — macro-F1 for structured-only / text-only / combined.

## Reproducibility

- Seed 42; stratified 70/15/15 split; all transforms fitted on the training split only (ColumnTransformer + Pipeline); test set evaluated once for the final numbers.
- Environment: Python 3.12, scikit-learn 1.9.1, LightGBM 4.7.0, pandas, NumPy, matplotlib, seaborn. Run time for the full analysis: 25.2 minutes (notebook execution).
- Data: `data/womens_clothing_reviews.csv` (public S3 mirror of the Kaggle file; see `data/README.md`). No datasets or model files are committed (see repo .gitignore).
- AI use: Muse (Meta) helped debug and draft the notebook structure and the wording of this analysis; every number was produced by running the notebook and was checked against its outputs.
