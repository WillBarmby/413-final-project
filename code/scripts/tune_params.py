from pathlib import Path

import numpy as np
import pandas as pd
from als_implementation import build_matrix
from recommender import ALSRecommender
from utils import percentile_rank

rng = np.random.default_rng(42)

fit = pd.read_parquet("data/prepped/small/train_small.parquet")
val = pd.read_parquet("data/prepped/small/val_small.parquet")
m = max(fit["u"].max(), val["u"].max()) + 1
n = max(fit["i"].max(), val["i"].max()) + 1

R = build_matrix(fit, m, n)
R_val = build_matrix(val, m, n)
out = Path("results/tuning.csv")
out.parent.mkdir(exist_ok=True)
for trial in range(20):
    lamda = 10 ** rng.uniform(-2, 2)  # 0.01 to 100
    alpha = 10 ** rng.uniform(0, 2)  # 1 to 100
    eps = 10 ** rng.uniform(-1, 2)  # .1 to 100
    als = ALSRecommender(f=50, alpha=alpha, lamda=lamda, eps=eps, iterations=15)
    als.fit(R)
    score = percentile_rank(als, R_val)

    row = {
        "trial": trial,
        "lamda": lamda,
        "alpha": alpha,
        "eps": eps,
        "f": 50,
        "iterations": 15,
        "rank": score,
    }
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(row, flush=True)
