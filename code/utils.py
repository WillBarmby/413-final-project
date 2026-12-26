from pathlib import Path

import numpy as np
import pandas as pd


def load_data(
    input: Path,
    listener_min=20,
    user_min=10,
    parquet_path=Path("data/filtered.parquet"),
):
    df = pd.read_csv(
        input,
        sep="\t",
        header=None,
        names=["user", "mbid", "artist", "plays"],
        quoting=3,
        on_bad_lines="skip",
    )
    df = df.dropna(subset=["artist"])
    df["artist"] = df["artist"].str.strip().str.lower()
    df = df[(df["artist"] != "") & (df["plays"] > 0)]
    df = df.groupby(["user", "artist"], as_index=False)["plays"].sum()

    # Filter the df by artist listener count, keeping only artists with at least listener_min listeners
    listeners = df["artist"].value_counts()
    keep = listeners[listeners >= listener_min].index
    df = df[df["artist"].isin(keep)]

    # Filter by users with at least user_min artists listened to
    users = df["user"].value_counts()
    keep = users[users >= user_min].index
    df = df[df["user"].isin(keep)]
    df.to_parquet(str(parquet_path), index=False)
    return df


def evaluate(model, R_test, top_n=10):
    recalls = []
    m = R_test.shape[0]
    for u in range(m):
        testing_items = R_test.indices[R_test.indptr[u] : R_test.indptr[u + 1]]
        recs = model.recommend(u, top_n=top_n)
        hits = np.isin(recs, testing_items).sum()
        recalls.append(hits / min(len(testing_items), top_n))
    return np.mean(recalls)


def percentile_rank(model, R_test):
    total, weight = 0.0, 0.0
    for u in range(R_test.shape[0]):
        start, end = R_test.indptr[u], R_test.indptr[u + 1]
        if start == end:
            continue
        items = R_test.indices[start:end]
        plays = R_test.data[start:end]

        scores = model.score(u)
        # delete the items (artists) the model saw in training.
        seen = model.R.indices[model.R.indptr[u] : model.R.indptr[u + 1]]
        ranked = np.sort(np.delete(scores, seen))
        left = np.searchsorted(ranked, scores[items], side="left")
        right = np.searchsorted(ranked, scores[items], side="right")
        above = len(ranked) - right
        tied = right - left - 1
        rank = (above + tied / 2) / (len(ranked) - 1)
        total += plays @ rank
        weight += plays.sum()
    return 100 * total / weight


def make_train_split(df: pd.DataFrame, split=0.2):
    """Hold out `split` of each user's rows for testing. Returns (train, test)."""
    df["u"] = df["user"].astype("category").cat.codes
    df["i"] = df["artist"].astype("category").cat.codes
    df = df.drop(columns=["user"])
    test = df.groupby("u").sample(frac=split, random_state=42)
    train = df.drop(test.index)
    return train, test
