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
    iterations,
    f,
    alpha,
    eps,  # epsilon
    lambda_,  # lambda
    seed=42,
):
    # Seeding gives every call the same starting Y
    # for a given f, so runs with different f or lambda are comparable.
    rng = np.random.default_rng(seed=seed)

    # Determine the number of users and items
    m, n = R.shape
    # seed item latent factors at random values to begin
    Y = rng.normal(scale=0.01, size=(n, f))
    # user latent factors
    X = np.zeros((m, f))

    # Transpose the sparse matrix R and converts it to CSR format. Used later but pulled out of loop for efficiency
    Rt = R.T.tocsr()
    for k in range(iterations):  # number of iterations
        t0 = time.time()
        X_old, Y_old = X.copy(), Y.copy()  # I save these for comparison later.

        # Compute Y^TY in advance, as shown in paper
        YtY = Y.T @ Y
        for u in range(m):
            # Grab the start and end indices of the non-zero entries for user u in the sparse matrix R, our collection of r_ui values.
            start, end = R.indptr[u], R.indptr[u + 1]

            # Get the actual item indices that user u has interacted with
            items = R.indices[start:end]

            # Get the corresponding play counts for those items
            plays = R.data[start:end]

            # Get the latent factors for the items that user u has interacted with
            Y_u = Y[items]

            # Compute the confidence for each item based on the number of plays
            c = 1 + alpha * np.log1p(plays / eps)

            # Reshape the confidence values to be a column vector
            d = (c - 1).reshape(-1, 1)

            # Compute the left-hand side matrix
            A = YtY + Y_u.T @ (d * Y_u) + lambda_ * np.eye(f)

            # Compute right-hand side vector
            b = Y_u.T @ c

            # Solve using Cholesky decomposition and backwards and forwards iteration
            X[u] = solve(A, b, assume_a="pos")
            #  YtY and Y_u^T D Y_u are positive semidefinite (D >= 0), and adding lambda*I
            # with lambda > 0 makes A positive definite, so we can use the Cholesky decomposition
            # this way, we avoid calculating the inverse of A, which is computationally expensive and numerically unstable

        # Repeat process for Y
        XtX = X.T @ X
        for i in range(n):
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
    return X, Y


if __name__ == "__main__":
    from config import tuned_params as p

    train_data = pd.read_parquet("data/prepped/train.parquet")
    m, n = train_data["u"].max() + 1, train_data["i"].max() + 1
    R = build_matrix(train_data, m, n)
    save_npz("data/R.npz", R)
    X, Y = run_als(
        R,
        iterations=p["iterations"],
        f=p["f"],
        alpha=p["alpha"],
        eps=p["eps"],
        lambda_=p["lamda"],
    )
    np.save("data/X.npy", X)
    np.save("data/Y.npy", Y)
