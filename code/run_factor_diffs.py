import time

import numpy as np
import pandas as pd
from als import run_als
from main import run_all_recommends
from scipy.sparse import csr_array, load_npz, save_npz

training_data = pd.read_parquet("data/train_small.parquet")
testing_data = pd.read_parquet("data/test_small.parquet")
m = max(training_data["u"].max(), testing_data["u"].max()) + 1
n = max(training_data["i"].max(), testing_data["i"].max()) + 1
R = load_npz("data/R.npz")
print(f"R shape: {R.shape}, m: {m}, n: {n}")
R_test = csr_array(
    (np.ones(len(testing_data)), (testing_data["u"], testing_data["i"])),
    shape=(m, n),
)
rows = []
for f in [10, 20, 30, 40]:
    start = time.perf_counter()
    X, Y, _ = run_als(
        training_data, m, n, iterations=50, f=f, alpha=40.0, eps=1, lambda_=0.1
    )
    np.save(f"data/X_{f}.npy", X)
    np.save(f"data/Y_{f}.npy", Y)
    train_seconds = time.perf_counter() - start
    results = run_all_recommends(m, X, Y, R, R_test, top_n=10)
    rows.append({"f": f, "train_seconds": train_seconds, **results})
    print(rows[-1])
pd.DataFrame(rows).to_csv("data/factor_results_small.csv", index=False)
