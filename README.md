# books-recommender

Five recommender models on the Goodbooks-10k dataset, evaluated against a held-out test set, with an honest write-up of where each one works and where it doesn't.

The brief was the BTS Masters in Big Data and AI DDB-04 assignment. I built it as the only submission and went past the baseline into the advanced extensions.

## What's inside

- **User-based collaborative filtering** with scikit-learn `NearestNeighbors` on the sparse user-book matrix.
- **Item-based collaborative filtering** on the same matrix transposed.
- **Matrix factorisation** via truncated SVD using `scipy.sparse.linalg.svds`, mean-centred per user before decomposition.
- **Content-based filtering** with tf-idf vectorisation over user-assigned book tags. Editorial shelves (genres applied by Goodreads, not by users) are filtered out so the signal comes from actual reader behaviour.
- **Switching hybrid** that routes warm users (above a threshold of training ratings) to SVD and cold users to the content-based model.
- **Implicit feedback fold-in** using `to_read.csv` as a positive signal weighted at 3.0 in the SVD matrix.
- **Latent-factor scatter** coloured by each book's top user tag, as a visual sanity check on what the matrix factorisation has learned.

## Method

Filter rule. Drop users with fewer than 50 ratings and books with fewer than 50 ratings. After filtering, the matrix is 52,525 users by 9,991 books at 1.13% density. The full dataset is too long-tailed to evaluate cleanly without this.

Splits. 70/15/15 train/val/test split, with a minimum of 10 ratings per user in train so every user has enough history to evaluate.

Hyperparameter tuning. Small grids (SVD ranks 30/80/150, kNN k 20/40) on the validation set, picking by MAE.

Evaluation. MAE, MSE, RMSE on the held-out test set. One comparison table summarises the three CF methods.

## Findings

The headline test-set results, rounded to two decimals:

| Method | Test MAE | Test MSE | Test RMSE |
|---|---|---|---|
| Item-based kNN | 0.63 | 0.68 | 0.83 |
| SVD (matrix factorisation) | 0.69 | 0.81 | 0.90 |
| User-based kNN | 0.80 | 1.04 | 1.02 |

Item-based kNN wins on regression error. SVD is competitive and produces qualitatively better recommendations on the long tail. User-based kNN is the weakest.

Qualitative checks. Querying neighbours of *The Hunger Games* surfaces the trilogy and *Divergent*. The content-based model recommends boxed sets and sequels (it's seeing tag overlap). SVD finds books that share latent factors with high-rated items, including some less obvious matches.

The honest negative finding. Folding `to_read.csv` in as implicit positive signal at weight 3.0 slightly *worsens* the explicit-MSE on the test set. This is the right answer if you're optimising regression error. It's the wrong metric for what the experiment is really asking: the implicit-signal fold-in is meant to improve *ranking* quality, not regression accuracy. The correct evaluation would be NDCG or recall@k. The notebook flags this rather than burying it.

## Repo structure

```
books-recommender/
├── notebooks/
│   └── books_recommender.ipynb     # the deliverable
├── build_notebook.py               # source script that regenerates the notebook
├── smoke_test.py                   # 20-second sanity check across every code path
├── data/                           # not committed, see data/README.md
└── figures/                        # rendered charts go here on first run
```

## How to run

```bash
# Python 3.11 recommended
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Fetch the dataset (see data/README.md for the link)
# place CSVs in ./data/

# Quick sanity check (20 seconds, no notebook needed)
python smoke_test.py

# Full notebook run
jupyter notebook notebooks/books_recommender.ipynb
```

## Dataset

Goodbooks-10k by Zygmunt Zajac. Six CSVs covering 10,000 books, six million ratings, user-assigned tags, and `to_read` bookmarks. Permissive licence, see `data/README.md` for the source link and fetch instructions.

## What I'd do differently in production

- Switch the evaluation metric to ranking quality (NDCG@10, recall@k). Regression error misleads as a recommender quality signal once implicit feedback is in the loop.
- Add a temporal split so the model is evaluated on its ability to predict ratings the user gives next, not a random hold-out of past ratings.
- Replace truncated SVD with a proper matrix factorisation library (e.g. `implicit`'s ALS) for the implicit-feedback experiment, with the right loss function.
- Serve the model behind a thin FastAPI endpoint, with a redis cache for the top-k recommendations per user.
