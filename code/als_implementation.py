import time

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse import csr_array, save_npz


# code that builds the matrix R
def build_matrix(data, m, n):
    return csr_array((data["plays"], (data["u"], data["i"])), shape=(m, n))


# My Alternating Least Squares implementation
def run_als(
    R,
    iterations=10,
    f=50,
    alpha=40.0,
    eps=1,
    lambda_=0.1,
    seed=42,
):
    m, n = R.shape
    # Seeding here (not at module level) gives every call the same starting Y
    # for a given f, so runs with different f or lambda are comparable.
    rng = np.random.default_rng(seed=seed)
    Y = rng.normal(scale=0.01, size=(n, f))  # item latent factors
    X = np.zeros((m, f))  # user latent factors
    Rt = (
        R.T.tocsr()
    )  # This transposes the sparse matrix R and converts it to CSR format for efficient row slicing.
    # Was later in the code but brought out for efficiency.
    for k in range(iterations):  # number of iterations
        t0 = time.time()
        X_old, Y_old = X.copy(), Y.copy()
        YtY = Y.T @ Y
        for u in range(m):
            start, end = (
                R.indptr[u],
                R.indptr[u + 1],
            )  # This grabs the start and end indices of the non-zero entries for user u in the sparse matrix R
            items = R.indices[
                start:end
            ]  # This gets the actual item indices that user u has interacted with
            plays = R.data[
                start:end
            ]  # This gets the corresponding play counts for those items
            Y_u = Y[
                items
            ]  # This gets the latent factors for the items that user u has interacted with
            c = 1 + alpha * np.log1p(
                plays / eps
            )  # This computes the confidence for each item based on the number of plays
            d = (c - 1).reshape(
                -1, 1
            )  # This reshapes the confidence values to be a column vector

            A = YtY + Y_u.T @ (d * Y_u) + lambda_ * np.eye(f)  # Following the paper
            b = Y_u.T @ c  # This computes the right-hand side of the equation
            X[u] = solve(
                A, b, assume_a="pos"
            )  #  YtY and Y_u^T D Y_u are positive semidefinite (D >= 0), and adding lambda*I
            # with lambda > 0 makes A positive definite, so we can use the Cholesky decomposition
            # this way, we avoid calculating the inverse of A, which is computationally expensive and numerically unstable

        XtX = (
            X.T @ X
        )  # This computes the dot product of the user latent factors with themselves, which will be used in the next loop

        for i in range(n):  # same as above, but for items
            start, end = Rt.indptr[i], Rt.indptr[i + 1]
            users = Rt.indices[start:end]
            plays = Rt.data[start:end]
            X_i = X[users]
            c = 1 + alpha * np.log1p(plays / eps)
            d = (c - 1).reshape(-1, 1)
            A = XtX + X_i.T @ (d * X_i) + lambda_ * np.eye(f)
            b = X_i.T @ c
            Y[i] = solve(A, b, assume_a="pos")
        print(f"Iteration {k + 1} complete")
        dX = np.linalg.norm(X - X_old) / np.linalg.norm(X)
        dY = np.linalg.norm(Y - Y_old) / np.linalg.norm(Y)
        print(f"Change in X: {dX:.6f}, Change in Y: {dY:.6f}")
        print(f"Time for iteration {k + 1}: {time.time() - t0:.2f} seconds")
    # No saving in here: each caller picks its own file names, so a subset run
    # can never overwrite the full-data model.
    return (
        X,
        Y,
    )


if __name__ == "__main__":
    # Loaded here, not at module level, so importing run_als doesn't read the full 85 MB file.
    train_data = pd.read_parquet("data/train.parquet")
    m, n = train_data["u"].max() + 1, train_data["i"].max() + 1
    R = build_matrix(train_data, m, n)
    save_npz("data/R.npz", R)
    X, Y = run_als(R, iterations=40, f=50, alpha=40.0, eps=1, lambda_=0.1)
    np.save("data/X.npy", X)
    np.save("data/Y.npy", Y)
