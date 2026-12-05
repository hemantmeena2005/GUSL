"""
Least-Squares Normal Transform (LNT) for Secondary Feature Generation.
Linearly projects features onto a pseudo-orthogonal target space using regularized
normal equations to produce expressive complementary representations.
Reference:
- X. Wang, V. K. Mishra, and C.-C. J. Kuo, "Enhancing Edge Intelligence with Highly Discriminant LNT Features," IEEE BigData 2023.
- "GUSL-Dehaze," Section III-B3.
"""

from typing import Optional, Tuple
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from config import LNTConfig

class LeastSquaresNormalTransform:
    """
    Least-Squares Normal Transform (LNT):
    Given feature matrix X (n x ell) and superclass indicator matrix T (m x ell):
      Solves A X + B = T via normal equations:
      A = T X_c^T (X_c X_c^T + lambda I)^(-1)
      B = E[T] - A E[X]
    Mapped representation:
      d = A x + B  in R^m.
    """

    def __init__(self, config: Optional[LNTConfig] = None, num_classes: Optional[int] = None):
        self.config = config or LNTConfig()
        self.num_classes = num_classes or self.config.num_superclasses
        self.A: Optional[np.ndarray] = None  # Projection matrix (m, n)
        self.B: Optional[np.ndarray] = None  # Bias vector (m, 1)
        self.kmeans: Optional[MiniBatchKMeans] = None
        self.is_fitted: bool = False

    def _create_superclasses(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Create superclasses indicator matrix T in R^(m x ell).
        If supervision labels/targets y are provided, cluster target values;
        otherwise cluster features using MiniBatchKMeans.
        """
        N = X.shape[0]
        m = self.num_classes

        if y is not None:
            # Cluster based on target residual/intensity
            target = y.reshape(N, -1)
            self.kmeans = MiniBatchKMeans(n_clusters=m, random_state=42, n_init=3, batch_size=2048)
            labels = self.kmeans.fit_predict(target)
        else:
            # Cluster based on feature manifold
            self.kmeans = MiniBatchKMeans(n_clusters=m, random_state=42, n_init=3, batch_size=2048)
            labels = self.kmeans.fit_predict(X)

        # Build one-hot indicator matrix T of shape (m, N)
        T = np.zeros((m, N), dtype=np.float32)
        T[labels, np.arange(N)] = 1.0
        return T

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "LeastSquaresNormalTransform":
        """
        Fit LNT projection matrix A and bias B.
        Args:
            X: Input feature matrix of shape (N, n)
            y: Optional supervisory targets of shape (N,) or (N, C)
        """
        N, n = X.shape
        T = self._create_superclasses(X, y) # (m, N)
        m = T.shape[0]

        # X is (N, n), transpose to (n, N)
        X_t = X.T # (n, N)
        E_X = np.mean(X_t, axis=1, keepdims=True) # (n, 1)
        E_T = np.mean(T, axis=1, keepdims=True)   # (m, 1)

        # Centered matrices
        X_c = X_t - E_X # (n, N)
        T_c = T - E_T   # (m, N)

        # Normal equations: A = T_c X_c^T (X_c X_c^T + lambda * I)^(-1)
        # Covariance in feature space: (n, n)
        cov_XX = np.dot(X_c, X_c.T) # (n, n)
        reg_eye = self.config.reg_lambda * np.eye(n, dtype=np.float32)
        cov_XT = np.dot(T_c, X_c.T) # (m, n)

        try:
            # Solve A * (cov_XX + reg) = cov_XT  =>  A = cov_XT @ inv(cov_XX + reg)
            self.A = np.linalg.solve((cov_XX + reg_eye).T, cov_XT.T).T
        except np.linalg.LinAlgError:
            self.A = np.dot(cov_XT, np.linalg.pinv(cov_XX + reg_eye))

        self.B = E_T - np.dot(self.A, E_X) # (m, 1)
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform feature matrix X using learned LNT matrix A.
        Args:
            X: Input feature array of shape (..., n)
        Returns:
            d: Projected feature array of shape (..., m)
        """
        assert self.is_fitted, "LeastSquaresNormalTransform must be fitted before transform."
        orig_shape = X.shape
        n = orig_shape[-1]
        X_flat = X.reshape(-1, n) # (N, n)

        # d = A * x + B: (N, m)
        d_flat = np.dot(X_flat, self.A.T) + self.B.T # (N, m)
        out_shape = list(orig_shape[:-1]) + [self.num_classes]
        return d_flat.reshape(out_shape).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)
