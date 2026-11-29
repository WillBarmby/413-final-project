import os
import time

import numpy as np
import pandas as pd
from als import run_als
from main import run_all_recommends
from scipy.sparse import csr_array, save_npz

training_data = pd.read_parquet("data/train_small.parquet")
testing_data = pd.read_parquet("data/test_small.parquet")
m = max(training_data["u"].max(), testing_data["u"].max()) + 1
n = max(training_data["i"].max(), testing_data["i"].max()) + 1
print(f"m: {m}, n: {n}")
R_test = csr_array(
    (np.ones(len(testing_data)), (testing_data["u"], testing_data["i"])),
    shape=(m, n),
)
rows = []
for f in [10, 20, 30, 40]:
    start = time.perf_counter()
    # Use the R built from train_small inside run_als, so masking and
    # popularity counts always match the data ALS was trained on.
    X, Y, R = run_als(
        training_data, m, n, iterations=50, f=f, alpha=40.0, eps=1, lambda_=0.1
    )
    train_seconds = time.perf_counter() - start  # sweeps only, no file saves
    np.save(f"data/X_small_f{f}.npy", X)
    np.save(f"data/Y_small_f{f}.npy", Y)
    results = run_all_recommends(m, X, Y, R, R_test, top_n=10)
    rows.append({"f": f, "train_seconds": train_seconds, **results})
    print(rows[-1])
save_npz("data/R_small.npz", R)  # same for every f, so saved once

# results/ is not covered by .gitignore, so these numbers get committed.
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/factor_results_small.csv", index=False)
