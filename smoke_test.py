"""Compact end-to-end test of every code path in DDB_04_RecSys_solution.ipynb.

Sample sizes are reduced for sandbox runtime; the notebook itself uses larger
samples. The point of this script is to confirm every function works and to
catch syntax errors, shape mismatches, and edge cases before Marcus runs the
full notebook on his machine.
"""
import os, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
warnings.filterwarnings('ignore')
np.random.seed(42)

DATA_DIR = Path(os.environ.get(
    "DDB04_DATA_DIR",
    "/sessions/laughing-inspiring-brown/mnt/Data-driven Business/Session 11 - - Recommender Systems - Ricardo Garcia/ddb-04-recsys-assignment"))

def stage(name):
    print(f"\n[{time.strftime('%H:%M:%S')}] {name}")
    return time.time()

t_total = time.time()

t = stage("Load data")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")
books = pd.read_csv(DATA_DIR / "books.csv")
to_read = pd.read_csv(DATA_DIR / "to_read.csv")
tags = pd.read_csv(DATA_DIR / "tags.csv")
book_tags = pd.read_csv(DATA_DIR / "book_tags.csv")
print(f"  ratings {len(ratings):,}, books {len(books):,}, to_read {len(to_read):,}, tags {len(tags):,}, book_tags {len(book_tags):,}  ({time.time()-t:.1f}s)")

t = stage("EDA stats + filter + sparse build")
u_counts = ratings.groupby('user_id').size()
b_counts = ratings.groupby('book_id').size()
MIN_U, MIN_B = 50, 50
u_keep = u_counts[u_counts >= MIN_U].index
b_keep = b_counts[b_counts >= MIN_B].index
ratings_f = ratings[ratings.user_id.isin(u_keep) & ratings.book_id.isin(b_keep)].copy()
user_codes = pd.Categorical(ratings_f.user_id)
book_codes = pd.Categorical(ratings_f.book_id)
n_users = len(user_codes.categories); n_books = len(book_codes.categories)
R = sp.csr_matrix((ratings_f.rating.astype(np.float32).values, (user_codes.codes, book_codes.codes)),
                  shape=(n_users, n_books))
user_id_to_idx = {uid: i for i, uid in enumerate(user_codes.categories)}
idx_to_user_id = dict(enumerate(user_codes.categories))
book_id_to_idx = {bid: i for i, bid in enumerate(book_codes.categories)}
idx_to_book_id = dict(enumerate(book_codes.categories))
print(f"  matrix {R.shape}, {R.nnz:,} non-zero, density {R.nnz/(R.shape[0]*R.shape[1])*100:.3f}%  ({time.time()-t:.1f}s)")

t = stage("Item-kNN fit + similar_books test")
R_T = R.T.tocsr()
item_knn = NearestNeighbors(n_neighbors=11, metric='cosine', algorithm='brute', n_jobs=-1)
item_knn.fit(R_T)
def similar_books(bid, n=10):
    idx = book_id_to_idx[bid]
    d, i = item_knn.kneighbors(R_T[idx], n_neighbors=n+1)
    out = []
    for di, ii in zip(d[0][1:], i[0][1:]):
        b = idx_to_book_id[ii]
        meta = books[books.book_id == b].iloc[0]
        out.append((b, meta.title[:60], round(1-di, 3)))
    return out
print("  Hunger Games neighbours (top 3):", similar_books(1, 3))
print(f"  ({time.time()-t:.1f}s)")

t = stage("User-kNN fit + recommend test")
user_knn = NearestNeighbors(n_neighbors=21, metric='cosine', algorithm='brute', n_jobs=-1)
user_knn.fit(R)
def recommend_user_knn(uid, n=10, k=20):
    idx = user_id_to_idx[uid]
    d, i = user_knn.kneighbors(R[idx], n_neighbors=k+1)
    nb_idx, nb_sim = i[0][1:], 1-d[0][1:]
    nb_R = R[nb_idx]
    sim_vec = sp.csr_matrix(nb_sim.reshape(1, -1))
    weighted = sim_vec.dot(nb_R).toarray().flatten()
    counts = sim_vec.dot((nb_R != 0).astype(np.float32)).toarray().flatten()
    pred = np.divide(weighted, counts, out=np.zeros_like(weighted), where=counts > 0)
    pred[R[idx].toarray().flatten() > 0] = -np.inf
    top = np.argsort(pred)[::-1][:n]
    return [(idx_to_book_id[ti], books[books.book_id == idx_to_book_id[ti]].iloc[0].title[:50], round(float(pred[ti]),2)) for ti in top]
sample_user = int(ratings_f.user_id.iloc[42])
print(f"  user {sample_user} recs (top 3):", recommend_user_knn(sample_user, 3))
print(f"  ({time.time()-t:.1f}s)")

t = stage("SVD k=50 on full centred matrix")
sums = np.asarray(R.sum(axis=1)).flatten()
counts = np.asarray((R != 0).sum(axis=1)).flatten()
user_mean = np.where(counts > 0, sums/counts, 0).astype(np.float32)
coo = R.tocoo()
R_centred = sp.csr_matrix((coo.data - user_mean[coo.row], (coo.row, coo.col)), shape=R.shape).astype(np.float32)
U, sigma, Vt = svds(R_centred, k=50)
order = np.argsort(-sigma)
U, sigma, Vt = U[:, order], sigma[order], Vt[order, :]
def recommend_svd(uid, n=10):
    idx = user_id_to_idx[uid]
    pred = (U[idx] * sigma) @ Vt + user_mean[idx]
    pred[R[idx].toarray().flatten() > 0] = -np.inf
    top = np.argsort(pred)[::-1][:n]
    return [(idx_to_book_id[ti], books[books.book_id == idx_to_book_id[ti]].iloc[0].title[:50], round(float(pred[ti]),2)) for ti in top]
print(f"  user {sample_user} SVD recs (top 3):", recommend_svd(sample_user, 3))
print(f"  ({time.time()-t:.1f}s)")

t = stage("Train/val/test split + filter")
np.random.seed(42)
perm = np.random.permutation(len(ratings_f))
n_tr = int(len(ratings_f) * 0.70); n_vl = int(len(ratings_f) * 0.15)
train = ratings_f.iloc[perm[:n_tr]]
val_full = ratings_f.iloc[perm[n_tr:n_tr+n_vl]]
test_full = ratings_f.iloc[perm[n_tr+n_vl:]]
train_user_counts = train.groupby('user_id').size()
eligible = train_user_counts[train_user_counts >= 10].index
val_full = val_full[val_full.user_id.isin(eligible)]
test_full = test_full[test_full.user_id.isin(eligible)]
val = val_full.sample(n=min(1000, len(val_full)), random_state=42)
test = test_full.sample(n=min(1000, len(test_full)), random_state=42)

tr_uc = train.user_id.map(user_id_to_idx).values
tr_bc = train.book_id.map(book_id_to_idx).values
R_train = sp.csr_matrix((train.rating.astype(np.float32).values, (tr_uc, tr_bc)), shape=(n_users, n_books))
sums_tr = np.asarray(R_train.sum(axis=1)).flatten()
counts_tr = np.asarray((R_train != 0).sum(axis=1)).flatten()
user_mean_tr = np.where(counts_tr > 0, sums_tr/counts_tr, R_train.data.mean()).astype(np.float32)
coo_tr = R_train.tocoo()
centred_train = sp.csr_matrix((coo_tr.data - user_mean_tr[coo_tr.row], (coo_tr.row, coo_tr.col)), shape=R_train.shape).astype(np.float32)
print(f"  train {len(train):,}, val {len(val):,}, test {len(test):,}  ({time.time()-t:.1f}s)")

t = stage("eval_svd at 2 ranks")
def eval_svd_q(rank, df):
    U_, s_, Vt_ = svds(centred_train, k=rank)
    o = np.argsort(-s_); U_, s_, Vt_ = U_[:, o], s_[o], Vt_[o, :]
    ui = df.user_id.map(user_id_to_idx).values
    bi = df.book_id.map(book_id_to_idx).values
    preds = np.sum((U_[ui]*s_) * Vt_[:, bi].T, axis=1) + user_mean_tr[ui]
    preds = np.clip(preds, 1.0, 5.0)
    a = df.rating.values.astype(np.float32)
    return np.mean(np.abs(preds-a)), np.mean((preds-a)**2)
for r in [50, 100]:
    mae, mse = eval_svd_q(r, val)
    print(f"  SVD rank={r}: MAE={mae:.4f} MSE={mse:.4f}")
print(f"  ({time.time()-t:.1f}s)")

t = stage("eval_user_knn vectorised at k=20")
def eval_user_knn_q(k, df):
    knn = NearestNeighbors(n_neighbors=k+1, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(R_train)
    by_user = df.groupby('user_id')
    user_ids = list(by_user.groups.keys())
    uil = np.array([user_id_to_idx[u] for u in user_ids])
    d, i = knn.kneighbors(R_train[uil], n_neighbors=k+1)
    ap, aa = [], []
    for j, uid in enumerate(user_ids):
        ni = i[j][1:]; ns = (1-d[j][1:]).astype(np.float32)
        rows = by_user.get_group(uid)
        tb = rows.book_id.map(book_id_to_idx).values
        nb_R = R_train[ni][:, tb].toarray()
        mask = (nb_R > 0).astype(np.float32)
        ws = ns @ (nb_R * mask)
        cnt = ns @ mask
        preds = np.where(cnt > 0, ws / np.where(cnt == 0, 1, cnt), user_mean_tr[uil[j]])
        preds = np.clip(preds, 1.0, 5.0)
        ap.extend(preds.tolist()); aa.extend(rows.rating.tolist())
    ap, aa = np.array(ap), np.array(aa)
    return np.mean(np.abs(ap-aa)), np.mean((ap-aa)**2)
mae, mse = eval_user_knn_q(20, val)
print(f"  user-kNN k=20: MAE={mae:.4f} MSE={mse:.4f}")
print(f"  ({time.time()-t:.1f}s)")

t = stage("eval_item_knn at k=20 on tiny sample")
def eval_item_knn_q(k, df):
    R_T_tr = R_train.T.tocsr()
    knn = NearestNeighbors(n_neighbors=k+1, metric='cosine', algorithm='brute', n_jobs=-1)
    knn.fit(R_T_tr)
    unique_books = df.book_id.unique()
    book_to_pos = {b: ix for ix, b in enumerate(unique_books)}
    target = np.array([book_id_to_idx[b] for b in unique_books])
    d, i = knn.kneighbors(R_T_tr[target], n_neighbors=k+1)
    nbi = i[:, 1:]; nbs = 1 - d[:, 1:]
    preds, acts = [], []
    for uid, rows in df.groupby('user_id'):
        ui = user_id_to_idx[uid]
        ur = R_train[ui]
        rs = set(ur.indices.tolist())
        pos_map = {it: jj for jj, it in enumerate(ur.indices.tolist())}
        rated_ratings = ur.data.astype(np.float32)
        for _, r in rows.iterrows():
            p = book_to_pos[r.book_id]
            n_idx, n_sim = nbi[p], nbs[p]
            in_user = np.array([(ni in rs) for ni in n_idx])
            if not in_user.any():
                pred = user_mean_tr[ui]
            else:
                ri = n_idx[in_user]; rsim = n_sim[in_user]
                rr = np.array([rated_ratings[pos_map[x]] for x in ri])
                pred = float((rr * rsim).sum() / rsim.sum())
            preds.append(np.clip(pred, 1.0, 5.0)); acts.append(r.rating)
    preds, acts = np.array(preds), np.array(acts)
    return np.mean(np.abs(preds-acts)), np.mean((preds-acts)**2)
val_tiny = val.sample(n=300, random_state=42)
mae, mse = eval_item_knn_q(20, val_tiny)
print(f"  item-kNN k=20 (300): MAE={mae:.4f} MSE={mse:.4f}")
print(f"  ({time.time()-t:.1f}s)")

t = stage("tf-idf content + content-based recs")
bt = book_tags.merge(tags, on='tag_id', how='left')
EDIT = {'to-read','currently-reading','owned','books-i-own','default','favorites','favourites',
        'kindle','wish-list','wishlist','did-not-finish','dnf','abandoned','read','have-read',
        'all-time-favorites','audiobook','audio','ebook','hardcover','paperback','library',
        'i-own','my-books','books','general','5-stars','4-stars','3-stars','2-stars','1-star'}
bt = bt[~bt.tag_name.str.lower().isin(EDIT)]
bt = bt.sort_values(['goodreads_book_id','count'], ascending=[True, False]).groupby('goodreads_book_id').head(30)
def tag_doc(g):
    return ' '.join((t.replace(' ','_')+' ') * max(1, int(np.log1p(c))) for t,c in zip(g.tag_name.fillna(''), g['count'])).strip()
docs = bt.groupby('goodreads_book_id').apply(tag_doc).rename('doc')
book_docs = books[['book_id','goodreads_book_id']].merge(docs.reset_index(), on='goodreads_book_id', how='left')
book_docs['doc'] = book_docs['doc'].fillna('')
vec = TfidfVectorizer(min_df=5, max_df=0.5, max_features=5000)
book_tfidf = vec.fit_transform(book_docs.doc.values)
b_tfidf_row = {b: i for i, b in enumerate(book_docs.book_id.values)}
def similar_books_content(bid, n=10):
    row = book_tfidf[b_tfidf_row[bid]]
    sims = cosine_similarity(row, book_tfidf).flatten()
    top = np.argsort(sims)[::-1][1:n+1]
    return [(int(book_docs.iloc[ti].book_id), books[books.book_id == int(book_docs.iloc[ti].book_id)].iloc[0].title[:50], round(float(sims[ti]),3)) for ti in top]
print("  content-based Hunger Games (3):", similar_books_content(1, 3))
print(f"  ({time.time()-t:.1f}s)")

t = stage("Hybrid recommender (warm + cold)")
def recommend_hybrid(uid, n=10, cold_threshold=20):
    if uid not in user_id_to_idx:
        popular = books.nlargest(n, 'ratings_count')[['book_id','title']].head(3).values.tolist()
        return [('popularity', x) for x in popular]
    idx = user_id_to_idx[uid]
    nrat = R[idx].nnz
    if nrat >= cold_threshold:
        return [('svd', x) for x in recommend_svd(uid, n)[:3]]
    else:
        ur = R[idx]
        if ur.nnz > 0:
            best = ur.indices[np.argmax(ur.data)]
            return [('content', x) for x in similar_books_content(idx_to_book_id[best], n)[:3]]
        return [('popular', books.iloc[0].title[:30])]
print("  hybrid warm user:", recommend_hybrid(sample_user, 3)[:2])
cold_user = train.groupby('user_id').size().sort_values().head(1).index[0]
print(f"  hybrid cold user {cold_user}:", recommend_hybrid(int(cold_user), 3)[:2])
print(f"  ({time.time()-t:.1f}s)")

t = stage("to_read implicit feedback SVD")
to_read_f = to_read[to_read.user_id.isin(eligible) & to_read.book_id.isin(b_keep)].copy()
key_train = train[['user_id','book_id']].copy(); key_train['_in'] = 1
to_read_f = to_read_f.merge(key_train, on=['user_id','book_id'], how='left')
to_read_f = to_read_f[to_read_f['_in'].isna()].drop(columns=['_in'])
print(f"  to_read after dedup: {len(to_read_f):,}")
iuc = to_read_f.user_id.map(user_id_to_idx).values
ibc = to_read_f.book_id.map(book_id_to_idx).values
ivals = np.full(len(to_read_f), 3.0, dtype=np.float32)
all_uc = np.concatenate([tr_uc, iuc]); all_bc = np.concatenate([tr_bc, ibc])
all_v = np.concatenate([train.rating.astype(np.float32).values, ivals])
R_imp = sp.csr_matrix((all_v, (all_uc, all_bc)), shape=(n_users, n_books))
sums_imp = np.asarray(R_imp.sum(axis=1)).flatten()
counts_imp = np.asarray((R_imp != 0).sum(axis=1)).flatten()
um_imp = np.where(counts_imp > 0, sums_imp/counts_imp, R_imp.data.mean()).astype(np.float32)
coo_imp = R_imp.tocoo()
c_imp = sp.csr_matrix((coo_imp.data - um_imp[coo_imp.row], (coo_imp.row, coo_imp.col)), shape=R_imp.shape).astype(np.float32)
Ui, si, Vti = svds(c_imp, k=50)
oi = np.argsort(-si); Ui, si, Vti = Ui[:, oi], si[oi], Vti[oi, :]
tui = test.user_id.map(user_id_to_idx).values
tbi = test.book_id.map(book_id_to_idx).values
preds_imp = np.sum((Ui[tui]*si) * Vti[:, tbi].T, axis=1) + um_imp[tui]
preds_imp = np.clip(preds_imp, 1.0, 5.0)
acts = test.rating.values.astype(np.float32)
mae_imp = np.mean(np.abs(preds_imp-acts)); mse_imp = np.mean((preds_imp-acts)**2)
mae_pure, mse_pure = eval_svd_q(50, test)
print(f"  pure SVD: MAE={mae_pure:.4f} MSE={mse_pure:.4f}")
print(f"  enriched SVD: MAE={mae_imp:.4f} MSE={mse_imp:.4f}")
print(f"  ({time.time()-t:.1f}s)")

t = stage("Latent factor scatter (just compute, no plot)")
top_tag = bt.groupby('goodreads_book_id').first()['tag_name'].rename('top_tag').reset_index()
bf = pd.DataFrame({'book_id': [idx_to_book_id[i] for i in range(n_books)],
                   'f1': Vt[0, :], 'f2': Vt[1, :]})
bf = bf.merge(books[['book_id','goodreads_book_id']], on='book_id').merge(top_tag, on='goodreads_book_id', how='left')
print(f"  factor scatter ready: {len(bf):,} points, {bf.top_tag.nunique()} unique tags")
print(f"  ({time.time()-t:.1f}s)")

print(f"\nTOTAL: {time.time()-t_total:.1f}s")
