# make_subset.py
import numpy as np
import pandas as pd
from scipy.sparse import csr_array, load_npz


def run_all_recommends(m, X, Y, R, R_test, top_n=10):

    als_recalls = []
    pop_recalls = []
    item_counts = np.bincount(R.indices, minlength=R.shape[1])  # type: ignore
    popular_order = np.argsort(item_counts)[::-1]

    for u in range(m):
        testing_items = R_test.indices[R_test.indptr[u] : R_test.indptr[u + 1]]
        best = min(len(testing_items), top_n)
        als_recs = als_recommends(u, X, Y, R, top_n=top_n)
        pop_recs = popular_recommends(u, R, popular_order, top_n=top_n)
        als_hits = np.isin(als_recs, testing_items).sum()
        pop_hits = np.isin(pop_recs, testing_items).sum()
        als_recalls.append(als_hits / best)
        pop_recalls.append(pop_hits / best)
        print(u / m, end="\r")
    als_mean = np.mean(als_recalls)
    pop_mean = np.mean(pop_recalls)
    print(f"ALS Recall of {top_n}: {als_mean:.4f}")
    print(f"Popularity Recall of {top_n}: {pop_mean:.4f}")
    return {"als": als_mean, "popularity": pop_mean}


def als_recommends(
    u,
    X,
    Y,
    R,
    top_n=10,
):
    scores = X[u] @ Y.T
    played = R.indices[R.indptr[u] : R.indptr[u + 1]]
    scores[played] = (
        -np.inf
    )  # Set the scores of already played items to negative infinity so they won't be recommended
    top_items = np.argpartition(-scores, top_n)[:top_n]
    return top_items


def popular_recommends(u, R, popular_order, top_n=10):
    played = set(R.indices[R.indptr[u] : R.indptr[u + 1]])
    return [item for item in popular_order if item not in played][:top_n]


if __name__ == "__main__":

    training_data = pd.read_parquet("data/train.parquet")
    testing_data = pd.read_parquet("data/test.parquet")
    m = max(training_data["u"].max(), testing_data["u"].max()) + 1
    n = max(training_data["i"].max(), testing_data["i"].max()) + 1

    X = np.load("data/X.npy")
    Y = np.load("data/Y.npy")
    R = load_npz("data/R.npz")
    R_test = csr_array(
        (np.ones(len(testing_data)), (testing_data["u"], testing_data["i"])),
        shape=(m, n),
    )
    assert R.shape == (m, n)
    assert X.shape[0] == m and Y.shape[0] == n
    run_all_recommends(m, X, Y, R, R_test, top_n=10)
