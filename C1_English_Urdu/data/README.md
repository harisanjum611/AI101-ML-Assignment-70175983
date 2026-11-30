# Data — Task C1: English→Urdu NMT (OPUS-100 en-ur)

The dataset files in this folder are **not** committed to GitHub (see `.gitignore`).
Download them yourself:

## Source

**OPUS-100, English–Urdu** — Helsinki-NLP/opus-100, config `en-ur`
https://huggingface.co/datasets/Helsinki-NLP/opus-100

Official Hugging Face parquet files (no login needed):

- Train (753,913 pairs):
  https://huggingface.co/api/datasets/Helsinki-NLP/opus-100/parquet/en-ur/train/0.parquet
- Validation (2,000 pairs):
  https://huggingface.co/api/datasets/Helsinki-NLP/opus-100/parquet/en-ur/validation/0.parquet
- Test (2,000 pairs):
  https://huggingface.co/api/datasets/Helsinki-NLP/opus-100/parquet/en-ur/test/0.parquet

Save them in this folder as `train.parquet`, `validation.parquet`, `test.parquet`.
Each file has one column, `translation`, whose value is a dict `{"en": ..., "ur": ...}`.

## Alternative

With the `datasets` library:

```python
from datasets import load_dataset
ds = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```

## Pretrained model (Model 2)

Helsinki-NLP/opus-mt-en-ur (MarianMT):
https://huggingface.co/Helsinki-NLP/opus-mt-en-ur
— downloaded automatically by `transformers` when the notebook runs.

## Licence

OPUS data is freely available for research use; see https://opus.nlpl.eu/ and the
dataset card on Hugging Face for details.
