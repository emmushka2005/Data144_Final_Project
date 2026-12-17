# Using ML to Improve Product Quality According to Customer Needs

DATA 144 final project where we analyze Amazon beauty-product reviews to find recurring customer complaints and the product traits customers value, so that beauty brands, retailers and product teams can decide which issues to fix first. Star ratings alone don't say *why* a customer was unhappy; the review text does.

**Data:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), *All Beauty* category (701,528 reviews of 112,590 products).

## Pipeline

Run the notebooks in order. Each one reads the previous notebook's output from the project folder.

| Notebook | What it does | Reads | Writes |
|---|---|---|---|
| `01_EDA.ipynb` | Compares the Beauty and Health & Household categories; rating and length distributions | raw `*.jsonl.gz` files | `beauty_reviews.pkl`, `beauty_meta.pkl` |
| `02_Preprocessing.ipynb` | Removes duplicates and empty reviews, strips HTML / video / product-link markup, joins product metadata, adds star-based sentiment labels | `beauty_reviews.pkl`, `beauty_meta.pkl` | `beauty_clean.pkl` |
| `03_RepresentationLearning.ipynb` | Trains Word2Vec (skip-gram, 100 dimensions) on the review text and averages word vectors into one vector per review | `beauty_clean.pkl` | `beauty_review_vectors.npy` |
| `04_Clustering.ipynb` | k-means on the review vectors (K chosen with silhouette, elbow and manual reading), theme labels, PCA/UMAP plots | `beauty_clean.pkl`, `beauty_review_vectors.npy` | `cluster_labels.csv`, `figures/` |
| `05_Sentiment.ipynb` | Predicts sentiment from review text (VADER, Word2Vec + logistic regression, TF-IDF + logistic regression), evaluates against star ratings, compares sentiment across clusters, finds hidden complaints (4–5★ reviews with negative text) | `beauty_clean.pkl`, `beauty_review_vectors.npy`, `cluster_labels.csv` | `sentiment_predictions.csv`, `figures/` |
| `06_Complaints.ipynb` | NMF topic modeling of complaint reviews → ranked complaint categories; skin-reaction keyword check; product types from titles; praise themes from 5★ reviews | `beauty_clean.pkl`, `sentiment_predictions.csv`, `cluster_labels.csv` | `complaint_topics.csv`, `complaint_ranking.csv`, `figures/` |
| `07_LeakageAndModelComparison.ipynb` | Tests whether rating-only titles inflate sentiment scores, compares six model configurations, and checks which high-rated reviews are flagged as negative | `beauty_clean.pkl` | `07_model_comparison.csv`, `07_test_predictions.csv`, `figures/` |
| `08_BusinessDeepDive.ipynb` | Examines customer complaints across time, price ranges, and purchase verification status, analyzes helpful votes, and performs chi-square tests | `beauty_clean.pkl`, `beauty_meta.pkl`, `sentiment_predictions.csv`, `complaint_topics.csv` | `08_price_complaints.csv`, `08_price_summary.csv`, `08_statistical_tests.csv`, `figures/` |

## Setup

1. Install [Git LFS](https://git-lfs.com/) **before** cloning; the `.pkl`, `.npy` and `cluster_labels.csv` files are stored with LFS.
   ```
   git lfs install
   git clone https://github.com/emmushka2005/Data144_Final_Project.git
   ```
2. Install the Python packages. **pandas 3 is required**: the pickles were written with pandas 3 and fail to load in pandas 2.x.
   ```
   pip install -r requirements.txt
   ```
3. You only need the raw data to re-run `01_EDA.ipynb` (everything after it starts from the LFS files). Download from the [Amazon Reviews 2023 site](https://amazon-reviews-2023.github.io/) into the project folder:
   - [`All_Beauty.jsonl.gz`](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz) and [`meta_All_Beauty.jsonl.gz`](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz)
   - `Health_and_Household.jsonl.gz` and `meta_Health_and_Household.jsonl.gz` (large; only used for the category comparison)

## Working with the outputs

```python
import pandas as pd
import numpy as np

df = pd.read_pickle("beauty_clean.pkl")             # one row per review
vectors = np.load("beauty_review_vectors.npy")      # row i = review in row i of df
clusters = pd.read_csv("cluster_labels.csv")        # one row per review

df = df.join(clusters.set_index("clean_index")[["cluster_id", "theme_label"]])
```

**Join keys**
- `clean_index`: the index of `beauty_clean.pkl` (row label of the de-duplicated review table). Use it to join any per-review result back to the cleaned data.
- `row_position`: the row number in `beauty_review_vectors.npy` (and the position in `beauty_clean.pkl`).
- `cluster_id = -1` marks reviews with no word in the Word2Vec vocabulary (no usable vector); leave them out when comparing clusters.
- `sentiment_predictions.csv` (one row per review) and `complaint_topics.csv` (one row per complaint review) are also keyed by `clean_index`. The sentiment probabilities are out-of-fold: each review was scored by a model that did not see it during training.

**Main columns in `beauty_clean.pkl`**

| Column | Meaning |
|---|---|
| `clean_text` | Review text with markup removed and whitespace normalized (use this for modeling) |
| `text` | Original review text |
| `review_title` | Title the customer gave the review (cleaned the same way) |
| `rating` | 1–5 stars |
| `sentiment` | Star-based label: 1–2 = Negative, 3 = Neutral, 4–5 = Positive |
| `product_title`, `store`, `parent_asin` | Product information (`categories` is empty for every product in this category, so it was dropped) |
| `helpful_vote`, `verified_purchase`, `timestamp`, `review_length`, `user_id` | Other review fields |
