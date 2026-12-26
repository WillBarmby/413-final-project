# Tuning round 2 (15 more random trials, narrowed ranges), then a full-training-data
# rerun of the best 3 parameter sets from both rounds.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, "code")

import numpy as np
import pandas as pd
from als_implementation import build_matrix
from recommender import ALSRecommender
from utils import make_train_split, percentile_rank

COLS = ["trial", "lamda", "alpha", "eps", "f", "iterations", "rank"]
round2 = Path("results/tuning_2.csv")
full = Path("results/tuning_full.csv")


def matrices(fit, val):
    m = max(fit["u"].max(), val["u"].max()) + 1
    n = max(fit["i"].max(), val["i"].max()) + 1
    return build_matrix(fit, m, n), build_matrix(val, m, n)


def run(trial, lamda, alpha, eps, iterations, R, R_val, out):
    try:
        als = ALSRecommender(
            f=50, alpha=alpha, lamda=lamda, eps=eps, iterations=iterations
        )
        als.fit(R)
        score = float(percentile_rank(als, R_val))
        row = [trial, lamda, alpha, eps, 50, iterations, score]
        pd.DataFrame([row], columns=COLS).to_csv(
            out, mode="a", header=not out.exists(), index=False
        )
        print("RESULT", dict(zip(COLS, row)), flush=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()


Path("results").mkdir(exist_ok=True)
R, R_val = matrices(
    pd.read_parquet("data/prepped/small/train_small.parquet"),
    pd.read_parquet("data/prepped/small/val_small.parquet"),
)
rng = np.random.default_rng(43)
iterations = 15
for trial in range(20, 20 + iterations):
    lamda = 10 ** rng.uniform(0, 2)  # 1 to 100
    alpha = 10 ** rng.uniform(1, 2)  # 10 to 100
    eps = 10 ** rng.uniform(-1, np.log10(3))  # 0.1 to 3
    run(trial, lamda, alpha, eps, iterations, R, R_val, round2)

first = pd.read_csv("results/tuning.csv", header=None, names=COLS)
first = first.apply(pd.to_numeric, errors="coerce").dropna()
both = pd.concat([first, pd.read_csv(round2)])
best = both.nsmallest(3, "rank")
print(best.to_string(index=False), flush=True)

train, _ = make_train_split(df=pd.read_parquet("data/prepped/data.parquet"), split=0.2)
val = train.groupby("u").sample(frac=0.2, random_state=42)
R, R_val = matrices(train.drop(val.index), val)
for r in best.itertuples():
    run(int(r.trial), r.lamda, r.alpha, r.eps, iterations, R, R_val, full)  # type: ignore
print("DONE", flush=True)
