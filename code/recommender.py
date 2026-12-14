import numpy as np
from als_implementation import run_als
from scipy.sparse import csr_array


class Recommender:
    R: csr_array  # training matrix, set by each subclass's fit()

    def fit(self, R):
        raise NotImplementedError("Subclasses should implement this method.")

    def score(self, u):
        """Return a new arrray with one score per item."""
        raise NotImplementedError("Subclasses should implement this method.")

    def recommend(self, u, top_n=10):
        scores = self.score(u)
        scores[self.R[[u]].indices] = (
            -np.inf
        )  # hide already consumed items (played artists)
        return np.argpartition(-scores, top_n)[
            :top_n
        ]  # return the indices of the top_n items


class PopularityRecommender(Recommender):
    def fit(self, R):
        self.R = R
        self.counts = np.bincount(R.indices, minlength=R.shape[1]).astype(float)
        # Because of how csr stores data, counting R.indices counts
        # how many times each artist has been played by someone.
        # It is not total plays, it's total listeners.
        return self

    def score(self, u):
        return self.counts.copy()  # .copy is needed because .recommend could overwrite.


class ALSRecommender(Recommender):
    def __init__(self, f, alpha, lamda, eps, iterations=50):
        self.f = f
        self.alpha = alpha
        self.lamda = lamda
        self.eps = eps
        self.iterations = iterations

    def fit(self, R):
        self.R = R
        self.X, self.Y = run_als(
            R,
            iterations=self.iterations,
            f=self.f,
            alpha=self.alpha,
            eps=self.eps,
            lambda_=self.lamda,
        )
        return self

    def score(self, u):
        return (
            self.X[u] @ self.Y.T
        )  # This is the dot product of the user latent factors and the item latent factors, giving a score for each item for user u.


class KNNRecommender(Recommender):

    def fit(
        self,
        R,
    ):
        self.R = R
        self.item_norms = np.sqrt(self.R.power(2).sum(axis=0))
        self.item_norms[self.item_norms == 0] = (
            1  # to avoid nan in the scoring section.
        )
        self.Rt = R.T.tocsr()
        self.norms = np.asarray(
            self.item_norms
        ).ravel()  # turns iterm_norms into a 1d array.
        self.start = None
        return self

    # What we're doing here:
    #  I recieved a good bit of help from Claude in figuring out how to do this.
    # we're computing the cosine-similarity of different items, the same as they do in the paper.
    # for two items i and j, their cosine similarity is given by the familiar formula:
    # S_ij = cos(theta) = item_i • item_j / (vec_norm_i * vec_norm_j).
    # Putting all of these together yields the item*item matrix S.
    # Computing this for every item-item pair into a giant matrix S would take up a huge amount of memory.
    # so instead we note that we never actually need to build S for our goals.
    # we just want S * r_u. Remember that r_u is a given user u's row of R,
    # listing how many times they've played each artist.
    # So S * r_u returns an item-length vector ordinally estimating how much a user will like an artist,
    # given how many times they've played similar artists.
    # Right because each column j of S is a listing of how similar the row-items i are to item-j.
    # S can be written as S = D^(-1)(R^T)R(D^(-1)), where D is a diagonal matrix of the item norms.
    # This is the abstraction of the item-item pairs above into a whole matrix; multiplying
    # by the inverse of D is the equivalent of dividing by a given item's norm.
    # S * r_u = D^(-1)(R^T)R(D^(-1)) * r_u, and this allows us to perform significant speed ups
    # as we evaluate the expression right to left.
    def score(self, u, size=512):
        start = u - u % size
        if start != self.start:
            # takes a chunk of size size — gets the transpose and divides by the artists norms
            V = self.R[start : start + size].toarray().T / self.norms[:, None]

            # does the same as the commented out below but for a batch of user vectors
            self.block = (self.Rt @ (self.R @ V)) / self.norms[:, None]
            self.start = start
        return self.block[:, u - start].copy()
        # user_vector = self.R[u].toarray().flatten()
        # scores = self.R.T @ (self.R @ (user_vector / self.item_norms)) / self.item_norms

        # return scores
