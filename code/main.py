# make_subset.py
import os
import time

import pandas as pd
from als_implementation import build_matrix
from config import tuned_params
from recommender import ALSRecommender, KNNRecommender, PopularityRecommender
from utils import percentile_rank

if __name__ == "__main__":

    try:
        df = pd.read_parquet("data/prepped/data.parquet")
    except FileNotFoundError:
        raise SystemExit("Run load_and_clean.py to get the data ready first")

    # train, test = make_train_split(df, split=0.2)
    # test.to_parquet("data/test.parquet", index=False)
    # train.to_parquet("data/train.parquet", index=False)
    train = pd.read_parquet("data/prepped/train.parquet")
    test = pd.read_parquet("data/prepped/test.parquet")

    m = df["user"].nunique()
    n = df["artist"].nunique()
    R = build_matrix(train, m=m, n=n)
    R_test = build_matrix(test, m=m, n=n)

    als_recommendor = ALSRecommender(
        f=tuned_params["f"],
        alpha=tuned_params["alpha"],
        lamda=tuned_params["lamda"],
        eps=tuned_params["eps"],
        iterations=tuned_params["iterations"],
    )
    popularity_recommender = PopularityRecommender()
    knn_recommender = KNNRecommender()
    recommenders = {
        "als": als_recommendor,
        "popularity": popularity_recommender,
        "knn": knn_recommender,
    }
    rows = []
    for name, model in recommenders.items():
        start = time.perf_counter()
        model.fit(R)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        score = percentile_rank(model, R_test)
        eval_seconds = time.perf_counter() - start
        rows.append(
            {
                "model": name,
                "fit_seconds": fit_seconds,
                "eval_seconds": eval_seconds,
                "rank": score,
            }
        )
        print(rows[-1])
        os.makedirs("results", exist_ok=True)
        pd.DataFrame(rows).to_csv("results/fit_and_eval_results.csv", index=False)
