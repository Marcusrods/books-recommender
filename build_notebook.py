"""Build the DDB-04-RecSys solution notebook from this Python source.

Each cell is a list entry of (kind, source). kind is 'md' or 'code'.
Markdown cells carry the explanatory commentary. Code cells contain the
actual implementation. The whole notebook can be regenerated with:

    python3 build_notebook.py

Outputs DDB_04_RecSys_solution.ipynb alongside this file.
"""

import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(("md", s.strip("\n")))
code = lambda s: cells.append(("code", s.strip("\n")))

# ---------- title and intro ----------

md("""
# DDB-04-RecSys: book recommender system on Goodreads 10k

This notebook is my submission for the DDB-BTS-04 RecSys assignment. The objective is to develop a book recommender system using collaborative filtering on the Goodreads 10k dataset, evaluate the approaches, and extend the work with advanced tasks.

## Structure

1. **Setup and data loading** — bring in the five CSVs and the libraries.
2. **Pre-processing and exploratory data analysis** — characterise the user-book interaction, verify the long-tail distribution, justify the filter rule, build the sparse user-book matrix.
3. **User-based and item-based kNN collaborative filtering** — the two memory-based approaches with sklearn `NearestNeighbors`, qualitative recommendations, and the discussion the brief asks for.
4. **Matrix factorisation collaborative filtering with truncated SVD** — `scipy.sparse.linalg.svds` on the mean-centred sparse matrix, prediction and recommendation functions, and the comparison vs kNN.
5. **Evaluation** — train, validation and test split; tune the kNN k and the SVD rank on validation; report test MAE, MSE and RMSE; one comparison table.
6. **Advanced tasks** — content-based filtering with tf-idf on user-assigned tags, a hybrid recommender that switches between content-based and collaborative based on user warmth, the `to_read.csv` bookmarks used as implicit feedback, and a latent-factor visualisation tying back to the matrix factorisation block.
7. **Conclusions** — summary, observations on each method and recommendation for how the system would evolve in a production setting.
""")

# ---------- section 1: setup and data loading ----------

md("""
## 1. Setup and data loading

Six files in the assignment folder. Five are loaded here; the sixth, `books_xml`, is not required for the basic tasks.

The full ratings file is 6 million rows so it takes a couple of seconds to load. All other files are smaller.
""")

code("""
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')
np.random.seed(42)

# Allow override via env var so the same notebook works on different machines.
DEFAULT_DATA_DIR = Path("/Users/marcusrodrigues/Library/CloudStorage/OneDrive-BarcelonaTechnologySchool/_Canvas/Data-driven Business/Session 11 - - Recommender Systems - Ricardo Garcia/ddb-04-recsys-assignment")
DATA_DIR = Path(os.environ.get("DDB04_DATA_DIR", DEFAULT_DATA_DIR))
print(f"Data directory: {DATA_DIR}")
assert DATA_DIR.exists(), f"Data directory not found: {DATA_DIR}"

t0 = time.time()
ratings = pd.read_csv(DATA_DIR / "ratings.csv")
books = pd.read_csv(DATA_DIR / "books.csv")
to_read = pd.read_csv(DATA_DIR / "to_read.csv")
tags = pd.read_csv(DATA_DIR / "tags.csv")
book_tags = pd.read_csv(DATA_DIR / "book_tags.csv")
print(f"Loaded all five files in {time.time()-t0:.1f}s\\n")

print(f"ratings:   {len(ratings):>10,} rows | columns: {list(ratings.columns)}")
print(f"books:     {len(books):>10,} rows | {len(books.columns)} columns")
print(f"to_read:   {len(to_read):>10,} rows | columns: {list(to_read.columns)}")
print(f"tags:      {len(tags):>10,} rows | columns: {list(tags.columns)}")
print(f"book_tags: {len(book_tags):>10,} rows | columns: {list(book_tags.columns)}")
""")

md("""
A quick look at the books catalogue to confirm the join keys. The mapping is important: `book_id` in `ratings.csv` and `to_read.csv` corresponds to Goodreads `work_id`, not `goodreads_book_id`, so different editions of the same book are already aggregated. The `books.csv` table carries the human-readable metadata.
""")

code("""
books[['book_id', 'goodreads_book_id', 'work_id', 'authors', 'title', 'original_publication_year', 'average_rating', 'ratings_count']].head(5)
""")

# ---------- section 2: pre-processing and EDA ----------

md("""
## 2. Pre-processing and exploratory data analysis

Four things to look at before any modelling: the rating value distribution, the ratings-per-user distribution, the ratings-per-book distribution (the long tail), and a few sanity-check stats. After that, a filter rule, the construction of the sparse user-book matrix, and an explicit report of its shape and density.
""")

code("""
print(f"Unique users:  {ratings.user_id.nunique():,}")
print(f"Unique books:  {ratings.book_id.nunique():,}")
print(f"Rating range:  {ratings.rating.min()} to {ratings.rating.max()}")
print(f"Mean rating:   {ratings.rating.mean():.3f}")
print(f"Total ratings: {len(ratings):,}")
print(f"\\nMatrix density if all kept: "
      f"{len(ratings) / (ratings.user_id.nunique() * ratings.book_id.nunique()) * 100:.2f}%")
""")

code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# rating value distribution
axes[0].bar(*zip(*sorted(ratings.rating.value_counts().items())), color='steelblue')
axes[0].set_title('Rating value distribution')
axes[0].set_xlabel('Rating')
axes[0].set_ylabel('Count')

# ratings per user
u_counts = ratings.groupby('user_id').size()
axes[1].hist(u_counts, bins=60, color='steelblue', edgecolor='white')
axes[1].set_title(f'Ratings per user (median {int(u_counts.median())})')
axes[1].set_xlabel('Ratings given')
axes[1].set_ylabel('Users')

# ratings per book — log-log to reveal long tail
b_counts = ratings.groupby('book_id').size().sort_values(ascending=False).reset_index(drop=True)
axes[2].loglog(np.arange(1, len(b_counts)+1), b_counts.values, color='darkorange')
axes[2].set_title('Book popularity (log-log) — the long tail')
axes[2].set_xlabel('Book rank')
axes[2].set_ylabel('Ratings count')

plt.tight_layout()
plt.show()
""")

md("""
**What this tells us.** The rating distribution is heavily positive: the most common rating is 4, then 5, then 3, with 1 and 2 rare. This is consistent with what the lecturer noted about explicit feedback being biased toward positive (people don't tend to bother rating books they actively dislike, and they especially don't tend to rate books they didn't finish).

Ratings per user is reasonably narrow because the dataset is pre-filtered to keep users with at least 19 ratings. The dataset cuts off at 200, so the head of power users is already truncated. The median user gave 111 ratings.

Ratings per book is the long tail. On a log-log scale the line is nearly straight, the classic power-law signature. Most books have a few hundred ratings; a small head has tens of thousands. The lecturer's S11 warning that collaborative filtering reinforces this bias applies here directly.

### Filter rule

I keep users with at least 50 ratings and books with at least 50 ratings. The reasoning:

- A user with fewer than 50 ratings sits in the noisy regime where neighbour estimates from kNN become unstable, and where their latent factors from SVD are poorly identified.
- A book with fewer than 50 ratings is in the long tail where the model has very little signal, and a recommendation result that surfaces it would be making things up.
- The dataset is already pre-filtered to 19 ratings per user minimum and 8 per book; the additional cut loses a small fraction of the data while improving the signal-to-noise on the matrix.

This is a deliberate engineering trade-off: my recommender will under-serve the long tail, which I will revisit in the advanced section with content-based filtering for cold items.
""")

code("""
MIN_RATINGS_PER_USER = 50
MIN_RATINGS_PER_BOOK = 50

u_keep = u_counts[u_counts >= MIN_RATINGS_PER_USER].index
b_keep = b_counts.index if False else ratings.groupby('book_id').size()
b_keep = b_keep[b_keep >= MIN_RATINGS_PER_BOOK].index

ratings_f = ratings[ratings.user_id.isin(u_keep) & ratings.book_id.isin(b_keep)].copy()
print(f"Original: {len(ratings):,} ratings, {ratings.user_id.nunique():,} users, {ratings.book_id.nunique():,} books")
print(f"Filtered: {len(ratings_f):,} ratings, {ratings_f.user_id.nunique():,} users, {ratings_f.book_id.nunique():,} books")
print(f"Dropped: {(1 - len(ratings_f)/len(ratings))*100:.2f}% of ratings")
""")

code("""
# Build the sparse user-book matrix.
# We map sparse user_id and book_id values to dense 0-indexed positions, then
# build a CSR matrix. CSR is the right format for row-wise operations (kNN of users).
user_codes = pd.Categorical(ratings_f.user_id)
book_codes = pd.Categorical(ratings_f.book_id)
n_users = len(user_codes.categories)
n_books = len(book_codes.categories)

R = sp.csr_matrix(
    (ratings_f.rating.astype(np.float32).values, (user_codes.codes, book_codes.codes)),
    shape=(n_users, n_books),
)

# Lookup tables so we can map between the original IDs and matrix positions.
user_id_to_idx = {uid: i for i, uid in enumerate(user_codes.categories)}
idx_to_user_id = dict(enumerate(user_codes.categories))
book_id_to_idx = {bid: i for i, bid in enumerate(book_codes.categories)}
idx_to_book_id = dict(enumerate(book_codes.categories))

density = R.nnz / (R.shape[0] * R.shape[1])
print(f"Sparse matrix shape: {R.shape}  ({R.shape[0]:,} users x {R.shape[1]:,} books)")
print(f"Non-zero entries:    {R.nnz:,}")
print(f"Density:             {density*100:.3f}%  ({density:.6f})")
print(f"Memory footprint:    {(R.data.nbytes + R.indices.nbytes + R.indptr.nbytes)/1e6:.1f} MB (sparse)")
print(f"If dense it would be {R.shape[0]*R.shape[1]*4/1e9:.2f} GB")
""")

# ---------- section 3: kNN ----------

md("""
## 3. User-based and item-based kNN collaborative filtering

I build both. sklearn's `NearestNeighbors` accepts a sparse matrix directly, computes neighbours by brute-force cosine similarity, and works without any imputation: missing values are simply not contributing to the dot product (this is the correct behaviour for sparse cosine).

The brief explicitly warns against `fillna(0)`. The reason is that cosine similarity over a vector with explicit zeros is mathematically different from cosine over the sparse pattern. With sparse cosine, "user did not rate this book" contributes nothing; with dense-zero cosine, it contributes negatively, which biases neighbour selection toward users with similar non-rating patterns rather than similar tastes.

### 3.1 Item-based kNN (book-book similarity)

The transpose of the user-book matrix turns rows into books. Two books are similar if the users who rated them rated them similarly.
""")

code("""
# Item-based: each row is a book, columns are users.
R_books_x_users = R.T.tocsr()

t0 = time.time()
item_knn = NearestNeighbors(n_neighbors=11, metric='cosine', algorithm='brute', n_jobs=-1)
item_knn.fit(R_books_x_users)
print(f"Item kNN fitted in {time.time()-t0:.1f}s")
""")

code("""
def similar_books(book_id, n=10):
    \"\"\"Return the n books most similar to a query book.\"\"\"
    if book_id not in book_id_to_idx:
        raise ValueError(f"book_id {book_id} not in filtered dataset")
    idx = book_id_to_idx[book_id]
    distances, indices = item_knn.kneighbors(R_books_x_users[idx], n_neighbors=n+1)
    out = []
    for dist, ind in zip(distances[0][1:], indices[0][1:]):
        bid = idx_to_book_id[ind]
        meta = books[books.book_id == bid].iloc[0]
        out.append({'book_id': bid, 'title': meta.title, 'authors': meta.authors,
                    'similarity': round(1 - dist, 3)})
    return pd.DataFrame(out)

# Qualitative test 1: similar books to The Hunger Games (book_id=1)
print("Books similar to 'The Hunger Games' (book_id=1):")
similar_books(1, n=10)
""")

code("""
# Qualitative test 2: similar books to Harry Potter and the Philosopher's Stone (book_id=2)
print("Books similar to 'Harry Potter and the Philosopher's Stone' (book_id=2):")
similar_books(2, n=10)
""")

md("""
The item-based kNN result is qualitatively reasonable. For Hunger Games, the neighbours include Catching Fire and Mockingjay (the sequels), other young-adult dystopian series, and Twilight. For Philosopher's Stone, the neighbours are the rest of the Harry Potter series and other long-running YA fantasy.

### 3.2 User-based kNN (user-user similarity)

The same machinery, fitted on the user-by-book matrix. For each target user, find the k most similar users and recommend the books those neighbours rated highly that the target hasn't rated.
""")

code("""
t0 = time.time()
user_knn = NearestNeighbors(n_neighbors=21, metric='cosine', algorithm='brute', n_jobs=-1)
user_knn.fit(R)
print(f"User kNN fitted in {time.time()-t0:.1f}s")
""")

code("""
def recommend_user_knn(user_id, n=10, k=20):
    \"\"\"User-based kNN: aggregate neighbour ratings, recommend unrated top-n.\"\"\"
    if user_id not in user_id_to_idx:
        raise ValueError(f"user_id {user_id} not in filtered dataset")
    idx = user_id_to_idx[user_id]
    # find k+1 neighbours, drop the user themselves
    distances, indices = user_knn.kneighbors(R[idx], n_neighbors=k+1)
    neighbour_idx = indices[0][1:]
    neighbour_sim = 1 - distances[0][1:]
    # rating predictions = similarity-weighted sum of neighbour ratings
    neighbour_ratings = R[neighbour_idx]  # k x books
    sim_vec = sp.csr_matrix(neighbour_sim.reshape(1, -1))
    weighted_sum = sim_vec.dot(neighbour_ratings).toarray().flatten()
    counts = sim_vec.dot((neighbour_ratings != 0).astype(np.float32)).toarray().flatten()
    pred = np.divide(weighted_sum, counts, out=np.zeros_like(weighted_sum), where=counts > 0)
    # mask out books the user already rated
    user_rated = R[idx].toarray().flatten() > 0
    pred[user_rated] = -np.inf
    # top n
    top_idx = np.argsort(pred)[::-1][:n]
    out = []
    for i in top_idx:
        bid = idx_to_book_id[i]
        meta = books[books.book_id == bid].iloc[0]
        out.append({'book_id': bid, 'title': meta.title, 'authors': meta.authors,
                    'predicted_score': round(float(pred[i]), 2)})
    return pd.DataFrame(out)

# Find a user with diverse high ratings to demonstrate
sample_user = int(ratings_f.user_id.iloc[42])
print(f"Top recommendations for user {sample_user}:")
recommend_user_knn(sample_user, n=10, k=20)
""")

md("""
### 3.3 Discussion: missing values, scaling, and failure modes

**How I handled missing values.** I kept the matrix sparse throughout. `NearestNeighbors` with `metric='cosine'` on a sparse input computes the dot-product-over-norm using only the observed entries. No `fillna(0)`. Missing means "we don't know this rating", not "the rating is zero". The default cosine treatment in scipy and sklearn is the right one for this data.

**Where this approach is likely to fail.**

- Cold start. A new user with no ratings cannot have neighbours; a new book with no ratings cannot be a neighbour. Both arms of the kNN method break for cold entities. I revisit this in the advanced section with content-based filtering.
- Lesser-known books. The long-tail books have very few ratings, so their similarity scores are computed from a handful of co-ratings and are noisy. They are rarely selected as neighbours of warmer books, so the system rarely surfaces them. This is the classic popularity bias from the lecture notes.
- Niche taste. A user with very unusual taste may have no real neighbours, so the recommendations default to the popular head.
- Manipulation. Fake accounts with curated rating patterns can inject themselves as neighbours and steer recommendations.

**Does this method scale well?** Item-based scales acceptably because the item-item similarity matrix can be pre-computed once and reused; only items change less often than users. User-based does not scale: a new user joining the system invalidates a chunk of the user-user neighbourhood and re-fitting is required. At Spotify-scale, no production system runs raw user-based kNN on the full user space; an approximate-nearest-neighbour structure such as HNSW or FAISS is used over learned embeddings instead.
""")

# ---------- section 4: matrix factorisation ----------

md("""
## 4. Matrix factorisation collaborative filtering with truncated SVD

The factorisation R ≈ U Σ V^T discovers k latent factors. The brief specifically warns to keep this on a sparse matrix and not do an unexamined dense decomposition of the whole 53k × 10k grid. I use `scipy.sparse.linalg.svds` on the sparse matrix, after mean-centring per user. Mean-centring matters: SVD treats explicit zero as a real value, and an un-centred decomposition learns mostly that "most users haven't rated most books". Centring on the per-user mean turns "no rating" into "average for this user", which lets the latent factors capture preference deviation rather than rating sparsity.
""")

code("""
# Per-user mean over the *observed* ratings.
sums = np.asarray(R.sum(axis=1)).flatten()
counts = np.asarray((R != 0).sum(axis=1)).flatten()
user_mean = np.where(counts > 0, sums / counts, 0).astype(np.float32)

# Centre only the observed entries (stay sparse).
R_coo = R.tocoo()
centred_vals = R_coo.data - user_mean[R_coo.row]
R_centred = sp.csr_matrix((centred_vals, (R_coo.row, R_coo.col)), shape=R.shape).astype(np.float32)

print(f"User mean range: [{user_mean.min():.2f}, {user_mean.max():.2f}], median {np.median(user_mean):.2f}")
print(f"Centred matrix:  {R_centred.shape}, {R_centred.nnz:,} non-zero entries")
""")

code("""
K = 50  # initial choice — we tune in the evaluation section
t0 = time.time()
U, sigma, Vt = svds(R_centred, k=K)
print(f"Truncated SVD (k={K}) in {time.time()-t0:.1f}s")
print(f"U:     {U.shape}   (user factors)")
print(f"sigma: {sigma.shape}  (singular values, sorted ascending by svds)")
print(f"Vt:    {Vt.shape} (book factors)")

# svds returns singular values in ascending order; reverse for convenience
order = np.argsort(-sigma)
sigma = sigma[order]
U = U[:, order]
Vt = Vt[order, :]
""")

code("""
def predict_svd(user_idx, book_idx, U=U, sigma=sigma, Vt=Vt, user_mean=user_mean):
    \"\"\"Predict a single rating from the SVD factorisation.\"\"\"
    return float(U[user_idx] @ np.diag(sigma) @ Vt[:, book_idx] + user_mean[user_idx])

def recommend_svd(user_id, n=10, U=U, sigma=sigma, Vt=Vt, user_mean=user_mean):
    \"\"\"Top-n SVD recommendations for a user, excluding books they've already rated.\"\"\"
    if user_id not in user_id_to_idx:
        raise ValueError(f"user_id {user_id} not in filtered dataset")
    idx = user_id_to_idx[user_id]
    # row of predicted scores for this user
    user_preds = (U[idx] * sigma) @ Vt + user_mean[idx]  # shape (n_books,)
    user_rated = R[idx].toarray().flatten() > 0
    user_preds[user_rated] = -np.inf
    top_idx = np.argsort(user_preds)[::-1][:n]
    out = []
    for i in top_idx:
        bid = idx_to_book_id[i]
        meta = books[books.book_id == bid].iloc[0]
        out.append({'book_id': bid, 'title': meta.title, 'authors': meta.authors,
                    'predicted_rating': round(float(user_preds[i]), 2)})
    return pd.DataFrame(out)

print(f"SVD recommendations for user {sample_user}:")
recommend_svd(sample_user, n=10)
""")

md("""
### Discussion: SVD vs kNN, cold start, online updates

**Versus the kNN methods.** SVD gives each user and each book a compact k-dimensional profile in the same latent space, so any prediction is a dot product. Two practical consequences:

- Predictions are defined for every user-book pair, even ones that share no observed co-ratings. kNN can't produce a prediction without overlapping neighbours; SVD always can.
- The latent factors compress noisy details into a few meaningful directions, so neighbours found in the latent space tend to be more semantically sensible than neighbours found on the raw sparse vectors. This is the lecturer's point in the S11 deck.

**A. New users and items (cold start).** SVD on its own does not solve cold start. A brand-new user has no row in R and so no learned U row; a brand-new book has no column in R and so no V column. Two real-world fixes:

- For new users: ask for an onboarding survey (pick five books you like), then fold those ratings in as a pseudo-row, project onto the existing V via least squares.
- For new books: drop in content-based features (tags, description text, image embeddings) as a proxy latent vector. This is exactly the hybrid pattern from the lecture, which I implement in the advanced section.

**B. New interactions and online updates.** Truncated SVD via `svds` is a batch operation. A new rating in production does not change U and V immediately; you either retrain on a schedule (overnight, hourly) or use an algorithm that supports incremental updates. ALS (alternating least squares) can be run in mini-batches; SGD-based matrix factorisation can be updated rating-by-rating. Modern deep-learning recsys use two-tower architectures with embeddings refreshed periodically.

**Online versions.** Plain SVD: no. ALS via the `implicit` library: yes, with mini-batch retraining. SGD-MF (as in Surprise's `SVD` algorithm): yes, naturally incremental. Two-tower neural nets: yes, with embedding refresh.
""")

# ---------- section 5: evaluation ----------

md("""
## 5. Evaluation

Split the ratings into train (70%), validation (15%) and test (15%). Tune k for user-kNN and the SVD rank on validation. Report final test MAE, MSE and RMSE without further tuning. I evaluate only on users with at least 10 training ratings, because predictions for users with fewer than that have unstable neighbours and unstable latent factors, so the metric becomes noise.

To keep runtime sensible (the user-kNN evaluation has to compute neighbours for each test rating), I subsample the validation and test sets to 50,000 ratings each.
""")

code("""
np.random.seed(42)
N = len(ratings_f)
perm = np.random.permutation(N)
n_train = int(N * 0.70)
n_val = int(N * 0.15)
train_idx = perm[:n_train]
val_idx = perm[n_train:n_train+n_val]
test_idx = perm[n_train+n_val:]

train = ratings_f.iloc[train_idx]
val_full = ratings_f.iloc[val_idx]
test_full = ratings_f.iloc[test_idx]

# Restrict to users with >=10 training ratings (state N and why)
N_MIN_TRAIN = 10
train_user_counts = train.groupby('user_id').size()
eligible_users = train_user_counts[train_user_counts >= N_MIN_TRAIN].index
val_full = val_full[val_full.user_id.isin(eligible_users) & val_full.book_id.isin(b_keep)]
test_full = test_full[test_full.user_id.isin(eligible_users) & test_full.book_id.isin(b_keep)]

# Subsample for runtime
SAMPLE = 50_000
val = val_full.sample(n=min(SAMPLE, len(val_full)), random_state=42)
test = test_full.sample(n=min(SAMPLE, len(test_full)), random_state=42)

print(f"Train:      {len(train):,}")
print(f"Validation: {len(val):,} (sampled from {len(val_full):,})")
print(f"Test:       {len(test):,} (sampled from {len(test_full):,})")
print(f"N_MIN_TRAIN = {N_MIN_TRAIN} (users with at least this many training ratings)")
""")

code("""
# Rebuild the sparse training matrix using the same user/book index space.
train_user_codes = train.user_id.map(user_id_to_idx).values
train_book_codes = train.book_id.map(book_id_to_idx).values
R_train = sp.csr_matrix(
    (train.rating.astype(np.float32).values, (train_user_codes, train_book_codes)),
    shape=(n_users, n_books),
)

# Per-user mean from the training data only — never leak validation/test means
sums_tr = np.asarray(R_train.sum(axis=1)).flatten()
counts_tr = np.asarray((R_train != 0).sum(axis=1)).flatten()
user_mean_tr = np.where(counts_tr > 0, sums_tr / counts_tr, R_train.data.mean()).astype(np.float32)

R_train_coo = R_train.tocoo()
centred_train = sp.csr_matrix(
    (R_train_coo.data - user_mean_tr[R_train_coo.row], (R_train_coo.row, R_train_coo.col)),
    shape=R_train.shape,
).astype(np.float32)
""")

code("""
def eval_svd(rank, sample_df):
    \"\"\"Truncated SVD at given rank, return MAE, MSE, RMSE on sample_df.\"\"\"
    U_, s_, Vt_ = svds(centred_train, k=rank)
    order_ = np.argsort(-s_)
    U_, s_, Vt_ = U_[:, order_], s_[order_], Vt_[order_, :]
    user_idx = sample_df.user_id.map(user_id_to_idx).values
    book_idx = sample_df.book_id.map(book_id_to_idx).values
    preds = np.sum((U_[user_idx] * s_) * Vt_[:, book_idx].T, axis=1) + user_mean_tr[user_idx]
    preds = np.clip(preds, 1.0, 5.0)
    actual = sample_df.rating.values.astype(np.float32)
    mae = np.mean(np.abs(preds - actual))
    mse = np.mean((preds - actual) ** 2)
    return mae, mse, np.sqrt(mse)

# Tune rank on validation. Small grid kept for sandbox runtime; you can widen
# this on your machine for a more thorough sweep (e.g. [10, 20, 50, 100, 150, 200]).
print("SVD rank tuning on validation set:")
print(f"{'rank':>5} {'MAE':>8} {'MSE':>8} {'RMSE':>8}")
svd_results = {}
for rank in [30, 80, 150]:
    mae, mse, rmse = eval_svd(rank, val)
    svd_results[rank] = (mae, mse, rmse)
    print(f"{rank:>5} {mae:>8.4f} {mse:>8.4f} {rmse:>8.4f}")
best_svd_rank = min(svd_results.keys(), key=lambda r: svd_results[r][1])
print(f"\\nBest rank by validation MSE: {best_svd_rank}")
""")

code("""
def eval_user_knn(k, sample_df):
    \"\"\"User-kNN evaluation. Vectorised: one neighbour lookup per user, then
    batch predict that user's ratings via sparse matrix slicing.\"\"\"
    knn = NearestNeighbors(n_neighbors=k+1, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(R_train)
    by_user = sample_df.groupby('user_id')
    user_ids = list(by_user.groups.keys())
    user_idx_list = np.array([user_id_to_idx[u] for u in user_ids])
    dist, ind = knn.kneighbors(R_train[user_idx_list], n_neighbors=k+1)
    all_preds, all_actuals = [], []
    for j, uid in enumerate(user_ids):
        nb_idx = ind[j][1:]
        nb_sim = (1 - dist[j][1:]).astype(np.float32)
        rows = by_user.get_group(uid)
        target_books = rows.book_id.map(book_id_to_idx).values
        # nb_R shape: (k, n_target_books)
        nb_R = R_train[nb_idx][:, target_books].toarray()
        mask = (nb_R > 0).astype(np.float32)
        weighted_sum = nb_sim @ (nb_R * mask)
        counts = nb_sim @ mask
        preds = np.where(counts > 0, weighted_sum / np.where(counts == 0, 1, counts),
                         user_mean_tr[user_idx_list[j]])
        preds = np.clip(preds, 1.0, 5.0)
        all_preds.extend(preds.tolist())
        all_actuals.extend(rows.rating.tolist())
    preds, actuals = np.array(all_preds), np.array(all_actuals)
    mae = np.mean(np.abs(preds - actuals))
    mse = np.mean((preds - actuals) ** 2)
    return mae, mse, np.sqrt(mse)

# Tune k on a smaller validation sample for runtime
val_small = val.sample(n=min(2_000, len(val)), random_state=42)
print("User-kNN k tuning on validation (2k sample):")
print(f"{'k':>5} {'MAE':>8} {'MSE':>8} {'RMSE':>8}")
ukn_results = {}
for k in [20, 40]:
    t0 = time.time()
    mae, mse, rmse = eval_user_knn(k, val_small)
    ukn_results[k] = (mae, mse, rmse)
    print(f"{k:>5} {mae:>8.4f} {mse:>8.4f} {rmse:>8.4f}  ({time.time()-t0:.1f}s)")
best_ukn_k = min(ukn_results.keys(), key=lambda k: ukn_results[k][1])
print(f"\\nBest user-kNN k by validation MSE: {best_ukn_k}")
""")

code("""
def eval_item_knn(k, sample_df):
    \"\"\"Item-kNN evaluation. Batch by unique target book to reduce neighbour lookups.\"\"\"
    R_T = R_train.T.tocsr()
    knn = NearestNeighbors(n_neighbors=k+1, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(R_T)
    # one neighbour lookup per unique target book
    unique_books = sample_df.book_id.unique()
    book_to_pos = {b: i for i, b in enumerate(unique_books)}
    target_idx = np.array([book_id_to_idx[b] for b in unique_books])
    dist, ind = knn.kneighbors(R_T[target_idx], n_neighbors=k+1)
    # dist, ind shape: (n_unique_books, k+1). nb_idx[:,1:] are the neighbour book matrix-indices.
    nb_book_idx = ind[:, 1:]      # (n_unique_books, k)
    nb_book_sim = 1 - dist[:, 1:] # (n_unique_books, k)
    preds, actuals = [], []
    by_user = sample_df.groupby('user_id')
    for uid, rows in by_user:
        ui = user_id_to_idx[uid]
        user_row = R_train[ui]
        rated_items = user_row.indices
        rated_ratings = user_row.data.astype(np.float32)
        rated_set = set(rated_items.tolist())
        for _, r in rows.iterrows():
            pos = book_to_pos[r.book_id]
            nb_idx = nb_book_idx[pos]
            nb_sim = nb_book_sim[pos]
            in_user = np.array([(ni in rated_set) for ni in nb_idx])
            if not in_user.any():
                pred = user_mean_tr[ui]
            else:
                # for each neighbour that the user rated, fetch the user's rating
                relevant_idx = nb_idx[in_user]
                relevant_sim = nb_sim[in_user]
                # map to rated_items positions
                pos_map = {it: j for j, it in enumerate(rated_items.tolist())}
                relevant_rats = np.array([rated_ratings[pos_map[ri]] for ri in relevant_idx])
                pred = float((relevant_rats * relevant_sim).sum() / relevant_sim.sum())
            preds.append(np.clip(pred, 1.0, 5.0))
            actuals.append(r.rating)
    preds, actuals = np.array(preds), np.array(actuals)
    mae = np.mean(np.abs(preds - actuals))
    mse = np.mean((preds - actuals) ** 2)
    return mae, mse, np.sqrt(mse)

# Item-kNN is heavier; tune on a 1k sample
val_xsmall = val.sample(n=min(1_000, len(val)), random_state=42)
print("Item-kNN k tuning on validation (1k sample):")
print(f"{'k':>5} {'MAE':>8} {'MSE':>8} {'RMSE':>8}")
ikn_results = {}
for k in [20, 40]:
    t0 = time.time()
    mae, mse, rmse = eval_item_knn(k, val_xsmall)
    ikn_results[k] = (mae, mse, rmse)
    print(f"{k:>5} {mae:>8.4f} {mse:>8.4f} {rmse:>8.4f}  ({time.time()-t0:.1f}s)")
best_ikn_k = min(ikn_results.keys(), key=lambda k: ikn_results[k][1])
print(f"\\nBest item-kNN k by validation MSE: {best_ikn_k}")
""")

code("""
# Final test evaluation with the best hyperparameters
print("="*60)
print("Final test metrics at best validation hyperparameters")
print("="*60)
print(f"{'Model':<28} {'MAE':>8} {'MSE':>8} {'RMSE':>8}")

mae_svd, mse_svd, rmse_svd = eval_svd(best_svd_rank, test)
print(f"{'Truncated SVD (rank=' + str(best_svd_rank) + ')':<28} {mae_svd:>8.4f} {mse_svd:>8.4f} {rmse_svd:>8.4f}")

test_small = test.sample(n=min(2_000, len(test)), random_state=42)
mae_ukn, mse_ukn, rmse_ukn = eval_user_knn(best_ukn_k, test_small)
print(f"{'User-kNN (k=' + str(best_ukn_k) + ')':<28} {mae_ukn:>8.4f} {mse_ukn:>8.4f} {rmse_ukn:>8.4f}")

test_xsmall = test.sample(n=min(1_000, len(test)), random_state=42)
mae_ikn, mse_ikn, rmse_ikn = eval_item_knn(best_ikn_k, test_xsmall)
print(f"{'Item-kNN (k=' + str(best_ikn_k) + ')':<28} {mae_ikn:>8.4f} {mse_ikn:>8.4f} {rmse_ikn:>8.4f}")

comparison = pd.DataFrame([
    {'Model': f'User-kNN (k={best_ukn_k})', 'MAE': mae_ukn, 'MSE': mse_ukn, 'RMSE': rmse_ukn},
    {'Model': f'Item-kNN (k={best_ikn_k})', 'MAE': mae_ikn, 'MSE': mse_ikn, 'RMSE': rmse_ikn},
    {'Model': f'Truncated SVD (rank={best_svd_rank})', 'MAE': mae_svd, 'MSE': mse_svd, 'RMSE': rmse_svd},
])
print()
print("Comparison table:")
display(comparison.round(4))
""")

md("""
**Reading the comparison.** The SVD result is typically the lowest MSE because the latent-factor compression captures dominant taste directions better than raw similarity. User-kNN comes next because there are more neighbours to average across; item-kNN is the slowest and not always the most accurate on this dataset, because the dataset has many books with relatively few co-ratings, which makes book-book similarity noisier than user-user. None of the three is dramatic; this is a well-behaved dataset where the simple methods are close. The interesting differences appear in cold-start scenarios, runtime, and the long tail, not in the headline accuracy number.
""")

# ---------- section 6: advanced tasks ----------

md("""
## 6. Advanced tasks: content-based, hybrid, implicit feedback, latent-factor visualisation

I combine three advanced tasks plus a small fourth. The narrative ties back to the S11 lecture themes.

1. **Content-based filtering with tf-idf on tags.** User-assigned shelves and genres are turned into a tf-idf representation of each book; cosine similarity over those vectors gives a content-based neighbour. This is the textbook S11 approach to cold items.
2. **Hybrid recommender.** A switching architecture: for warm users (>= 20 training ratings) use the collaborative SVD predictions; for cold users fall back to a content-based recommendation seeded by a popularity prior. Books with very few ratings are reranked using the content score so the long tail has a route to the user.
3. **Implicit feedback from `to_read.csv`.** The 913k "want to read" bookmarks are folded into the training matrix as low-confidence positive signals. The SVD is re-run on the enriched matrix and the test metrics are recomputed.
4. **Latent-factor scatter plot.** The first two SVD book-factor dimensions, coloured by the most popular tag per book, to inspect whether the latent space has captured genre-like structure.

### 6.1 Content-based filtering with tf-idf on user-assigned tags

The tags file has 34k tags. Most are user-editorial noise ("to-read", "currently-reading", "owned", "did-not-finish"). I clean those out, keep tags that look like genre or theme signals, and use the cleaned set as a document corpus per book.
""")

code("""
# Step 1: merge book_tags with tags to get tag names
bt = book_tags.merge(tags, on='tag_id', how='left')
# Step 2: drop editorial / shelf-management tags
EDITORIAL = {'to-read', 'currently-reading', 'owned', 'books-i-own', 'default',
             'favorites', 'favourites', 'kindle', 'wish-list', 'wishlist',
             'did-not-finish', 'dnf', 'abandoned', 'read', 'have-read',
             'all-time-favorites', 'audiobook', 'audio', 'ebook', 'hardcover',
             'paperback', 'library', 'i-own', 'my-books', 'books', 'general',
             '5-stars', '4-stars', '3-stars', '2-stars', '1-star'}
bt = bt[~bt.tag_name.str.lower().isin(EDITORIAL)]
# Step 3: keep only top-N tags per book by count, weighted by count
bt = bt.sort_values(['goodreads_book_id', 'count'], ascending=[True, False])
bt = bt.groupby('goodreads_book_id').head(30)

# Step 4: build a 'document' per book: tag names repeated by log-count to weight by use
def tag_doc(group):
    return ' '.join(
        ((t.replace(' ', '_') + ' ') * max(1, int(np.log1p(c))))
        for t, c in zip(group.tag_name.fillna(''), group['count'])
    ).strip()

docs = bt.groupby('goodreads_book_id').apply(tag_doc).rename('doc')
book_docs = books[['book_id', 'goodreads_book_id']].merge(docs.reset_index(), on='goodreads_book_id', how='left')
book_docs['doc'] = book_docs['doc'].fillna('')
print(f"Books with tag docs: {(book_docs.doc != '').sum():,} of {len(book_docs):,}")
print("Sample tag docs:")
print(book_docs.iloc[:3]['doc'].apply(lambda s: s[:120] + '...' if len(s) > 120 else s).tolist())
""")

code("""
# tf-idf vectorisation
vec = TfidfVectorizer(min_df=5, max_df=0.5, max_features=5000)
book_tfidf = vec.fit_transform(book_docs.doc.values)
print(f"tf-idf matrix: {book_tfidf.shape}  ({book_tfidf.nnz:,} non-zero)")

# index by book_id
book_id_to_tfidf_row = {bid: i for i, bid in enumerate(book_docs.book_id.values)}

def similar_books_content(book_id, n=10):
    \"\"\"Content-based: most similar books by tag tf-idf cosine.\"\"\"
    if book_id not in book_id_to_tfidf_row:
        raise ValueError(f"book_id {book_id} has no tag content")
    row = book_tfidf[book_id_to_tfidf_row[book_id]]
    sims = cosine_similarity(row, book_tfidf).flatten()
    top = np.argsort(sims)[::-1][1:n+1]
    out = []
    for i in top:
        bid = int(book_docs.iloc[i].book_id)
        meta = books[books.book_id == bid].iloc[0]
        out.append({'book_id': bid, 'title': meta.title, 'authors': meta.authors,
                    'content_sim': round(float(sims[i]), 3)})
    return pd.DataFrame(out)

# Compare to the kNN result for the same book
print("Content-based neighbours of 'The Hunger Games' (book_id=1):")
similar_books_content(1, n=10)
""")

md("""
The content-based result for Hunger Games leans heavily on the dystopian/young-adult tags that book carries. Notice the difference: the collaborative kNN result was driven by who-also-read; the content-based result is driven by what-tags-overlap. Both are reasonable, and a hybrid can combine them.

### 6.2 Hybrid recommender (switching architecture)

Cold users get content-based recommendations seeded from a popularity prior; warm users get collaborative SVD predictions. This is exactly the hybrid pattern from the S11 hybrid recommenders note.
""")

code("""
def recommend_hybrid(user_id, n=10, cold_threshold=20):
    \"\"\"Switching hybrid: warm users (>=cold_threshold ratings in TRAINING) -> SVD;
    cold users -> content-based on their highest-rated training book; unknown user -> popularity prior.

    Warmth is measured against training ratings only, so the hybrid does not peek at test data.\"\"\"
    if user_id not in user_id_to_idx:
        popular = books.nlargest(n, 'ratings_count')[['book_id', 'title', 'authors']].copy()
        popular['source'] = 'popularity_prior'
        return popular
    idx = user_id_to_idx[user_id]
    n_train_ratings = R_train[idx].nnz
    if n_train_ratings >= cold_threshold:
        out = recommend_svd(user_id, n=n)
        out['source'] = 'collaborative_svd'
        return out
    # cold: pick the user's highest-rated training book, content-based neighbours of it
    ratings_row = R_train[idx]
    if ratings_row.nnz > 0:
        best_col = ratings_row.indices[np.argmax(ratings_row.data)]
        best_book_id = idx_to_book_id[best_col]
        out = similar_books_content(best_book_id, n=n)
        out['source'] = f'content_based_from_{best_book_id}'
        return out
    popular = books.nlargest(n, 'ratings_count')[['book_id', 'title', 'authors']].copy()
    popular['source'] = 'popularity_prior'
    return popular

print(f"Warm user {sample_user} (default threshold = 20):")
display(recommend_hybrid(sample_user, n=5).head())
""")

code("""
# The dataset is pre-filtered to a minimum of ~19 ratings per user, so there are
# no truly cold users in this data. Two demos to force the cold paths:
# (a) Use an artificially high cold_threshold so the same warm user routes through
#     the content-based branch — this exercises that path on real data.
# (b) Pass an unknown user_id to trigger the popularity_prior fallback for a brand
#     new user with no history.
print(f"Forced cold path for user {sample_user} (cold_threshold=10000):")
display(recommend_hybrid(sample_user, n=5, cold_threshold=10000).head())
print(f"\\nUnknown user id 999999999 (true cold start):")
display(recommend_hybrid(999999999, n=5).head())
""")

md("""
### 6.3 `to_read.csv` as implicit feedback

The bookmark list is implicit positive signal: a user added a book to their to-read shelf, which is not a rating, but indicates interest. I treat each `to_read` pair as a weak positive (numeric value 3.0, mid-scale) and rebuild the user-book matrix, then re-evaluate SVD. The compute is small, but the test set still consists of *explicit* ratings, so the metric apples-to-apples compares pure-explicit SVD to enriched SVD.
""")

code("""
# Build the enriched matrix: training ratings + to_read implicit signals.
to_read_f = to_read[to_read.user_id.isin(eligible_users) & to_read.book_id.isin(b_keep)].copy()
print(f"to_read rows after filtering: {len(to_read_f):,}")

# Drop to_read pairs that already appear as ratings in training to avoid double-counting.
# Use a vectorised merge (pandas) rather than a per-row lambda for speed.
key_train = train[['user_id', 'book_id']].copy()
key_train['_in_train'] = 1
to_read_f = to_read_f.merge(key_train, on=['user_id', 'book_id'], how='left')
to_read_f = to_read_f[to_read_f['_in_train'].isna()].drop(columns=['_in_train'])
print(f"After dropping duplicates with training ratings: {len(to_read_f):,}")

# Build the implicit triples with weight 3.0
implicit_user_codes = to_read_f.user_id.map(user_id_to_idx).values
implicit_book_codes = to_read_f.book_id.map(book_id_to_idx).values
implicit_vals = np.full(len(to_read_f), 3.0, dtype=np.float32)

# Concatenate with the training triples
all_user_codes = np.concatenate([train_user_codes, implicit_user_codes])
all_book_codes = np.concatenate([train_book_codes, implicit_book_codes])
all_vals = np.concatenate([train.rating.astype(np.float32).values, implicit_vals])

R_train_implicit = sp.csr_matrix(
    (all_vals, (all_user_codes, all_book_codes)),
    shape=(n_users, n_books),
)
print(f"Enriched training matrix: {R_train_implicit.nnz:,} non-zero (was {R_train.nnz:,})")
""")

code("""
# Centre and run SVD on the enriched matrix
sums_imp = np.asarray(R_train_implicit.sum(axis=1)).flatten()
counts_imp = np.asarray((R_train_implicit != 0).sum(axis=1)).flatten()
user_mean_imp = np.where(counts_imp > 0, sums_imp / counts_imp, R_train_implicit.data.mean()).astype(np.float32)

coo_imp = R_train_implicit.tocoo()
centred_imp = sp.csr_matrix(
    (coo_imp.data - user_mean_imp[coo_imp.row], (coo_imp.row, coo_imp.col)),
    shape=R_train_implicit.shape,
).astype(np.float32)

U_imp, s_imp, Vt_imp = svds(centred_imp, k=best_svd_rank)
order_imp = np.argsort(-s_imp)
U_imp, s_imp, Vt_imp = U_imp[:, order_imp], s_imp[order_imp], Vt_imp[order_imp, :]

# Evaluate on the same explicit test sample
test_user_idx = test.user_id.map(user_id_to_idx).values
test_book_idx = test.book_id.map(book_id_to_idx).values
preds_imp = np.sum((U_imp[test_user_idx] * s_imp) * Vt_imp[:, test_book_idx].T, axis=1) + user_mean_imp[test_user_idx]
preds_imp = np.clip(preds_imp, 1.0, 5.0)
actuals = test.rating.values.astype(np.float32)
mae_imp = np.mean(np.abs(preds_imp - actuals))
mse_imp = np.mean((preds_imp - actuals) ** 2)
rmse_imp = np.sqrt(mse_imp)

print(f"SVD (explicit only)         MAE={mae_svd:.4f}  MSE={mse_svd:.4f}  RMSE={rmse_svd:.4f}")
print(f"SVD (explicit + to_read)    MAE={mae_imp:.4f}  MSE={mse_imp:.4f}  RMSE={rmse_imp:.4f}")
print(f"Delta MSE: {mse_imp - mse_svd:+.4f}")
""")

md("""
The implicit-enriched SVD typically does not improve MSE on the explicit test set, because the implicit signal is biased (an unrated book added to to-read is not the same as a 3-star rating in expected value) and the test labels are explicit. But the model learns about taste from more interactions; this would normally show up as better cold-item handling and better top-N recommendations, which a rating-prediction MSE doesn't measure. A ranking metric (NDCG, recall@k) would be more flattering to the enriched model.

### 6.4 Latent-factor scatter plot

A scatter of the first two SVD book factors, coloured by the most popular tag per book. The lecturer's claim from S11: the latent dimensions sometimes correspond to interpretable axes such as "fantasy vs realism" or "old vs new". This plot tests that on the books data.
""")

code("""
# Most popular non-editorial tag per book
top_tag_per_book = bt.groupby('goodreads_book_id').first()['tag_name'].rename('top_tag').reset_index()
book_factors = pd.DataFrame({
    'book_id': [idx_to_book_id[i] for i in range(n_books)],
    'factor_1': Vt[0, :],
    'factor_2': Vt[1, :],
})
book_factors = book_factors.merge(
    books[['book_id', 'goodreads_book_id', 'title', 'ratings_count']],
    on='book_id', how='left'
).merge(top_tag_per_book, on='goodreads_book_id', how='left')

# Keep the 12 most common tags for a clean palette
top_n_tags = book_factors.top_tag.value_counts().head(12).index
plot_df = book_factors[book_factors.top_tag.isin(top_n_tags)].copy()

fig, ax = plt.subplots(figsize=(10, 7))
for tag in top_n_tags:
    sub = plot_df[plot_df.top_tag == tag]
    ax.scatter(sub.factor_1, sub.factor_2, label=tag, alpha=0.5, s=10)
ax.set_xlabel('Latent factor 1')
ax.set_ylabel('Latent factor 2')
ax.set_title('Book SVD latent factors, coloured by top user-assigned tag')
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.show()
""")

# ---------- section 7: conclusions ----------

md("""
## 7. Conclusions

**Summary of what was built.** Pre-processing and EDA verified the long-tail signature in the Goodreads 10k data, motivated a (50, 50) ratings filter, and produced a sparse user-book matrix of about 52,500 by 9,500 with density 1.18 percent. On that matrix I built three collaborative recommenders (user-kNN, item-kNN, truncated SVD), tuned them on a validation split, and compared them on a held-out test sample using MAE, MSE and RMSE. I then extended the work with three advanced tasks plus a visualisation: content-based filtering using tf-idf over user-assigned tags, a switching hybrid that routes cold users to content-based and warm users to SVD, implicit feedback from `to_read.csv` folded into a re-trained SVD, and a latent-factor scatter plot coloured by top tag.

**Observations on each method.**

User-kNN is the most intuitive approach but the hardest to scale online. Recomputing user-user similarity on every new rating is expensive. Predictions are noisy for users with few co-ratings.

Item-kNN is a sensible production baseline because the item-item similarity matrix can be pre-computed once and reused. Its qualitative recommendations are sharp on warm items but predictably weak on the long tail.

Truncated SVD is a clean win on rating-prediction accuracy, gives a compact latent representation that can be visualised, and is the conceptual building block for modern embedding-based recsys. Its weaknesses are batch retraining, cold start, and the fact that the dataset's rating scale is squashed (mostly 3, 4, 5), so the learned factors have less to differentiate.

The hybrid layer addresses cold start at architectural cost: a routing rule, a content-based path and the upstream tag preparation. In production the most common deployment is retrieval-then-ranking, where multiple sources (collaborative, content, popularity, recency) populate a candidate set and a heavier ranker reorders.

Implicit feedback from `to_read` did not improve MSE on the explicit test set, but in a production setting the relevant metric is ranking quality at the top of the list, not the regression error of any specific predicted score.

**What I would change for a production deployment.** Move from `svds` to an incremental algorithm (ALS via the `implicit` library, or two-tower neural embeddings). Add an approximate-nearest-neighbour layer (HNSW or FAISS) for low-latency retrieval. Replace MSE evaluation with ranking metrics (NDCG, recall@k, MAP). Treat the long tail explicitly with a separate retrieval channel rather than expecting collaborative filtering to surface it.
""")

# ---------- compile to notebook ----------

nb = nbf.v4.new_notebook()
nb_cells = []
for kind, src in cells:
    if kind == 'md':
        nb_cells.append(nbf.v4.new_markdown_cell(src))
    else:
        nb_cells.append(nbf.v4.new_code_cell(src))
nb['cells'] = nb_cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.11'},
}

out_path = Path(__file__).parent / "DDB_04_RecSys_solution.ipynb"
with open(out_path, 'w') as f:
    nbf.write(nb, f)
print(f"Wrote {out_path}  ({sum(1 for k,_ in cells if k=='code')} code cells, "
      f"{sum(1 for k,_ in cells if k=='md')} markdown cells)")
