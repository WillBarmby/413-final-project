import os
import time

import pandas as pd
from als_implementation import build_matrix
from config import tuned_params
from recommender import ALSRecommender
from utils import percentile_rank

training_data = pd.read_parquet("data/prepped/train.parquet")
testing_data = pd.read_parquet("data/prepped/test.parquet")
m = max(training_data["u"].max(), testing_data["u"].max()) + 1
n = max(training_data["i"].max(), testing_data["i"].max()) + 1
R_test = build_matrix(testing_data, m, n)
rows = []
R = build_matrix(
    training_data, m, n
)  # Build the training matrix R once, outside the loop over f, since it doesn't depend on f.


for f in [1, 2, 5, 10, 20, 50, 100, 200]:
    als = ALSRecommender(
        f=f,
        alpha=tuned_params["alpha"],
        lamda=tuned_params["lamda"],
        eps=tuned_params["eps"],
        iterations=15,
    )
    start = time.perf_counter()
    als.fit(R=R)
    train_seconds = time.perf_counter() - start  # sweeps only, no file saves
    results = percentile_rank(als, R_test=R_test)
    rows.append({"f": f, "train_seconds": train_seconds, "results": results})
    print(rows[-1])

os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/factor_results.csv", index=False)
