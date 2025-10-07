import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.covariance import EmpiricalCovariance

class BalanceModel:
    def __init__(self, n_components=3, random_state=42):
        self.gmm = GaussianMixture(n_components=n_components, random_state=random_state)
        self.cov = EmpiricalCovariance()
        self.mu_ = None

    def fit(self, X):
        self.gmm.fit(X)
        self.mu_ = self.gmm.means_
        self.cov.fit(X)

    def balance_score(self, x):
        # Score = exp(-min Mahalanobis^2 to any centroid)
        dists = []
        for mu in self.mu_:
            diff = x - mu
            dist2 = self.cov.mahalanobis(diff.reshape(1, -1))[0]**2
            dists.append(dist2)
        return float(np.exp(-min(dists)))
