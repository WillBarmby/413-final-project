import numpy as np
import pandas as pd
from als import run_als
from scipy.sparse import save_npz

training_data = pd.read_parquet("data/train_small.parquet")
testing_data = pd.read_parquet("data/test_small.parquet")
m, n = training_data["u"].max() + 1, training_data["i"].max() + 1

X, Y, R = run_als(
    training_data, m, n, iterations=20, f=50, alpha=40.0, eps=1, lambda_=0.1
)
np.save("data/X_small.npy", X)
np.save("data/Y_small.npy", Y)
save_npz("data/R_small.npz", R)
