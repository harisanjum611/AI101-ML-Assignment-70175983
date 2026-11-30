# Task C1 — English→Urdu Neural Machine Translation: Results

**Task:** C1 English→Urdu NMT (OPUS-100 en-ur) · **Course:** AI-101, Fall 2026, University of Lahore
**Dataset:** OPUS-100 English–Urdu (Helsinki-NLP/opus-100, config `en-ur`), Hugging Face parquet files
**Seed:** 42 · **Hardware:** CPU-only VM, no GPU, torch threads = 2
**Notebook:** `C1_notebook.ipynb` (executed top to bottom) · **Checkpoint:** `model_best.pt` (19.9 MB, kept in the work folder only)

## 1. Cleaning — counts before and after each filter

Same five filters on every split: (1) empty pairs, (2) duplicate pairs, (3) length ratio > 3,
(4) sentences longer than 30 tokens, (5) target contains no Urdu script.

| Split | Before | Empty removed | Duplicates removed | Ratio > 3 removed | > 30 tokens removed | No Urdu script removed | After |
|---|---|---|---|---|---|---|---|
| Train | 753,913 | 0 | 29,505 | 5,458 | 311,721 | 1,274 | **405,955** |
| Validation | 2,000 | 0 | 140 | 50 | 524 | 21 | **1,265** |
| Test | 2,000 | 0 | 129 | 40 | 541 | 27 | **1,263** |

Note: the >30-token filter is the biggest cut (311,721 train pairs) — OPUS-100 en-ur contains many
long Quran/subtitle sentences. The cleaned test set is therefore **1,263 pairs, not 2,000**; every
test metric below is on those 1,263 pairs (MarianMT on the first 864 of them — see §4).

**Training subset used:** 20,000 pairs sampled from the 405,955 cleaned train pairs (seed 42).
Reason: CPU time-box — one epoch on 20,000 pairs already took 31.5 min on this VM.

## 2. Dataset statistics

| Statistic | Value |
|---|---|
| Train subset EN sentence length, mean / median (tokens) | 15.69 / 15.0 |
| Train subset UR sentence length, mean / median (tokens) | 15.41 / 15.0 |
| Raw EN word types in training subset | 9,374 |
| Raw UR word types in training subset | 13,703 |
| EN vocabulary (capped) | 5,004 (5,000 + `<pad>`, `<sos>`, `<eos>`, `<unk>`) |
| UR vocabulary (capped) | 5,004 (5,000 + `<pad>`, `<sos>`, `<eos>`, `<unk>`) |
| Test OOV rate, EN | 7.07% (1,167 / 16,518 tokens) |
| Test OOV rate, UR | 11.38% (1,815 / 15,945 tokens) |

Tokenisation: word-level (English lowercased, whitespace split; Urdu whitespace split), vocabulary
capped at 5k per language. The 5k cap (rather than 10k) keeps the output layer small enough to train
on CPU in the time-box; vocabularies were built on the training subset only (no leakage).

## 3. Models

| Model | Architecture / settings |
|---|---|
| **Model 1 (mine)** | GRU encoder–decoder + Bahdanau attention; embedding 256, hidden 256, 1 layer each, dropout 0.1; Adam lr 0.001, batch 64, teacher forcing 0.5, grad clip 1.0; 4,965,516 parameters |
| **Model 2 (pretrained)** | Helsinki-NLP/opus-mt-en-ur (MarianMT, 76,419,584 parameters), beam search k=4, max length 64, no fine-tuning |

**Training (Model 1):** 1 epoch only — train loss 5.876, validation loss 5.5503, **31.5 min**,
stopped by the 20-min-per-run time budget (checked at epoch boundaries). Early stopping
(patience 1) did not trigger because only one epoch completed.

## 4. Results (test set, n = 1,263 unless stated)

| Model | Decoding | sacreBLEU | chrF |
|---|---|---|---|
| Model 1 (GRU + attention) | greedy | **0.28** | **5.11** |
| Model 1 (GRU + attention) | beam k=4 | **0.28** | **5.11** |
| Model 2 (MarianMT opus-mt-en-ur) | beam k=4 | **24.17** | **44.61** |

- MarianMT was scored on the **first 864 of the 1,263 test sentences**: generation was stopped by a
  12-minute CPU time guard (864 sentences in 12.4 min). The guard and the exact n are reported here.
- Beam search made **no difference** for Model 1: identical BLEU/chrF and identical outputs in all
  10 examples below.

### BLEU by source-length bucket (Model 1, n = 1,263)

| Source length (tokens) | n | Greedy BLEU | Beam-4 BLEU |
|---|---|---|---|
| 1–5 | 154 | 0.06 | 0.06 |
| 6–10 | 391 | 0.22 | 0.22 |
| 11–15 | 294 | 0.17 | 0.17 |
| 16–20 | 203 | 0.29 | 0.29 |
| 21–30 | 221 | 0.45 | 0.45 |

BLEU is near zero in every bucket (0.06–0.45); there is no meaningful length trend.

## 5. Example translations (first 10 cleaned test pairs)

| # | Source (EN) | Reference (UR) | Model 1 greedy | Model 1 beam-4 | MarianMT |
|---|---|---|---|---|---|
| 1 | My 50 hours of community service meant cleaning a city I didn't care about. | کے بارے میں میں پرواہ نہیں ایک شہر کی صفائی کا مطلب کمیونٹی کی خدمت میری 50 گھنٹے | اور `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` | identical to greedy | کمیونٹی سروس کے 50 گھنٹے کا مطلب تھا کہ میں نے اس شہر کی صفائی نہیں کی تھی. |
| 2 | UM, HE'S MY MOM'S BOYFRIEND. | UM، وہ میری ماں اور پریمی کے. | `<unk>` × 7 | identical to greedy | Sangmin، وہ میری ماں کے دوست ہے. |
| 3 | Family lives in Kuwait. We've been listening in on their calls. | فون کال سننے سے پتہ چلا کہ اس کا خاندان کویت میں ہے | اور ہم نے ان کے `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` | identical to greedy | ہم نے ان کے فون پر سن رہے ہیں. |
| 4 | He created man | انسان کو پیدا کیا ہے | اور `<unk>` `<unk>` `<unk>` | identical to greedy | اسی نے انسان کو پیدا کیا۔ |
| 5 | WHEN THE SKY is split asunder, | جب آسمان شگافتہ ہوجائے گا | اور `<unk>` `<unk>` `<unk>` `<unk>` | identical to greedy | جب آسمان پھٹ جائے گا |
| 6 | It is most hateful in the sight of God if you say something and do not practice it. | اللہ کے نزدیک بہت سخت ناپسندیدہ بات یہ ہے کہ تم وہ بات کہو جو خود نہیں کرتے، | اور اس کے `<unk>` `<unk>` اور اور اور اور اور اور اور اور `<unk>` ہے اور اور `<unk>` ہے اور ہے | identical to greedy | اللہ کے نزدیک یہ بڑی ناراضی کی بات ہے کہ تم کہو ایسی بات جو کرو نہیں۔ |
| 7 | But why have not bracelets of gold been put upon him, or why have there not come with him angels as companions? | پھر کیوں اس کے اوپر سونے کے کنگن نہیں نازل کئے گئے اور کیوں اس کے ساتھ ملائکہ جمع ہوکر نہیں آئے | اور اس کے `<unk>` میں سے `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` `<unk>` | identical to greedy | پھر (اگر یہ سچا رسول ہے تو) اِس پر (پہننے کے لئے) سونے کے کنگن کیوں نہیں اتارے جاتے یا اِس کے ساتھ فرشتے جمع ہو کر (پے در پے) کیوں نہیں آجاتے؟، |
| 8 | His heart did not lie of what he saw. | (اُن کے) دل نے اُس کے خلاف نہیں جانا جو (اُن کی) آنکھوں نے دیکھا، | اور اس نے اس کے `<unk>` کے لئے `<unk>` کے لئے `<unk>` | identical to greedy | دل نے جھوٹ نہیں کہا جسے (پیغمبر نے) دیکھا |
| 9 | Blogger Mehreen Kasana wrote on her blog: | بلاگر مہرین کسانہ نے اپنے بلاگ پر لکھا: | `<unk>` × 6 | identical to greedy | وزیرِاعظم الوہ نے اپنے بلاگ پر لکھا: |
| 10 | I'm really, really scared, dad! | میں واقعی ہوں، واقعی ڈر، والد صاحب! | `<unk>` × 4 | identical to greedy | میں واقعی ہوں، واقعی ڈر، والد صاحب! |

## 6. Analysis

**(a) Gap to the pretrained model.** Enormous: sacreBLEU 0.28 vs 24.17, chrF 5.11 vs 44.61.
Three reasons: (1) training — one epoch (31.5 min) on 20,000 pairs vs pretraining on the full OPUS
collection (hundreds of millions of pairs) with subword tokenisation; (2) vocabulary — the 5k
word-level vocab leaves 11.38% of test Urdu tokens out of vocabulary; (3) possible contamination —
MarianMT was very likely trained on OPUS data itself, so some test sentences (or near-duplicates from
the same subtitle/Quran sources) may have appeared in its training data. My model never saw the test set.

**(b) Dominant errors.** `<unk>` dominates: the model emits the most frequent Urdu word ('اور', 'and')
followed by strings of `<unk>` — after one epoch it has barely learned content words. Repetition is
visible too (example 6 repeats 'اور'). Word order cannot really be judged since content words are
mostly missing; omission dominates over hallucination in Model 1 — it drops content rather than
inventing it. MarianMT is mostly fluent but hallucinates occasionally (ex. 2 invents 'Sangmin';
ex. 9 turns 'Blogger Mehreen Kasana' into 'وزیرِاعظم الوہ').

**(c) Sentence length and beam search.** BLEU is near zero in every length bucket, so there is no
meaningful length trend; the longest bucket scores slightly higher (0.45 vs 0.06), an artefact of
near-zero quality (longer references offer more chances for accidental n-gram matches). Beam search
(k=4) made no difference at all: identical BLEU/chrF and identical outputs in all 10 examples — with
a model this undertrained, the top beam and the greedy path pick the same tokens.

## 7. Figures

- `figures/fig_length_dist.png` — sentence-length histograms (train subset, EN/UR)
- `figures/fig_loss_curves.png` — train loss 5.876 / val loss 5.5503 (1 epoch)
- `figures/fig_bleu_by_length.png` — BLEU by source-length bucket (greedy vs beam-4)
- `figures/fig_attention.png` — Bahdanau attention heatmaps, test examples 5 and 8. Note: this PNG
  was regenerated after the notebook run with fixed y-axis label fonts (`<unk>`/`<eos>` labels were
  rendering as boxes in the Arabic font); the attention weights, sentences and checkpoint are
  identical to the notebook run.

## 8. Honest limitations

- Only **1 epoch** of training (CPU time-box; one epoch took 31.5 min on this shared-CPU VM).
- Training subset **20,000** of 405,955 cleaned pairs; full corpus not used.
- Test set is **1,263** pairs after cleaning (not 2,000); MarianMT scored on **864** of them (time guard).
- Word-level 5k vocabulary: **11.38% UR OOV** on test.
- MarianMT weights were downloaded directly (curl) after the `huggingface_hub` downloader stalled on
  the 300 MB file; SHA-256 verified against the hub blob hash before use. No MarianMT numbers were
  estimated or faked — every value above comes from the executed notebook (`results.json`).
- The first notebook execution was lost to a VM runtime restart during training; the notebook was
  re-executed from scratch afterwards (leaner config: 20k pairs, 5k vocab, 3-epoch cap, 20-min budget).
