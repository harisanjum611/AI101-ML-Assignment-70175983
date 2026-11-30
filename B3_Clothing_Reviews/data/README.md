# Data — B3 Women's E-Commerce Clothing Reviews

Source: Women's E-Commerce Clothing Reviews, Kaggle
(`nicapotato/womens-ecommerce-clothing-reviews`), CC0 Public Domain, 23,486 rows.

The dataset is NOT committed to the repository (see `.gitignore`).
Download it from one of these public sources:

1. Kaggle (needs a free Kaggle account + API token):
   `kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews --unzip`
   File: `Womens Clothing E-Commerce Reviews.csv`
2. Public mirror used for this work (no login needed, same file):
   `https://sagemaker-sample-files.s3.amazonaws.com/datasets/tabular/womens_clothing_ecommerce/Womens_Clothing_E-Commerce_Reviews.csv`

Place the CSV in this folder as `womens_clothing_reviews.csv` and run the
notebook top to bottom. Cleaning applied in the notebook: rows with an empty
`Review Text` are dropped (845 rows), Title and Review Text are merged into
one `text` field.
