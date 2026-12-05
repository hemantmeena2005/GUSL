"""
Relevant Feature Test (RFT) for Supervised Feature Selection in Regression.
Measures each feature's effect on prediction error by evaluating optimal 1D partitioning splits,
then ranks and selects the top-K most predictive features.
Reference:
- Y. Yang, W. Wang, H. Fu, and C.-C. J. Kuo, "On supervised feature selection from high dimensional feature spaces," 2022.
- "GUSL-Dehaze," Section III-B2 and Figure 2.
"""

from typing import List, Optional, Tuple
import numpy as np

from config import RFTConfig

class RelevantFeatureTest:
    """
    RFT for regression feature selection:
    For each feature j and candidate cut values f_t^j:
      Partitions into S_L (x_ij <= f_t^j) and S_R (x_ij > f_t^j)
      Computes weighted split MSE: L_t^j = (N_L * L_L + N_R * L_R) / N
      Score L_min^j = min_{t in T} L_t^j
    Ranks features ascending by L_min^j and retains top K features.
    """

    def __init__(self, config: Optional[RFTConfig] = None, top_k: Optional[int] = None):
        self.config = config or RFTConfig()
        self.top_k = top_k or self.config.top_k_features
        self.selected_indices: Optional[np.ndarray] = None
        self.feature_scores: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RelevantFeatureTest":
        """
        Evaluate and rank features.
        Args:
            X: Feature matrix of shape (N, D)
            y: Target values of shape (N,) or (N, 1)
        """
        N, D = X.shape
        y_flat = y.reshape(-1)

        # Subsample if dataset is very large for efficiency
        if N > self.config.sample_size:
            sample_idx = np.random.choice(N, self.config.sample_size, replace=False)
            X_eval = X[sample_idx]
            y_eval = y_flat[sample_idx]
            N_eval = self.config.sample_size
        else:
            X_eval = X
            y_eval = y_flat
            N_eval = N

        scores = np.zeros(D, dtype=np.float32)
        quantiles = np.linspace(0.05, 0.95, self.config.num_thresholds)

        for j in range(D):
            col = X_eval[:, j]
            col_min = np.min(col)
            col_max = np.max(col)

            # If constant feature, assign max variance penalty
            if col_max - col_min < 1e-8:
                scores[j] = float(np.var(y_eval))
                continue

            thresholds = np.quantile(col, quantiles)
            thresholds = np.unique(thresholds)

            min_split_loss = float(np.var(y_eval))

            for t_val in thresholds:
                left_mask = col <= t_val
                right_mask = ~left_mask

                n_left = np.sum(left_mask)
                n_right = N_eval - n_left

                if n_left < 2 or n_right < 2:
                    continue

                y_left = y_eval[left_mask]
                y_right = y_eval[right_mask]

                var_left = np.var(y_left)
                var_right = np.var(y_right)

                weighted_loss = (n_left * var_left + n_right * var_right) / N_eval
                if weighted_loss < min_split_loss:
                    min_split_loss = weighted_loss

            scores[j] = min_split_loss

        self.feature_scores = scores
        # Rank features in ascending order of MSE (lower error = higher predictive relevance)
        ranked_indices = np.argsort(scores)
        k = min(self.top_k, D)
        self.selected_indices = ranked_indices[:k]
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Select the top-K relevant features."""
        assert self.is_fitted, "RelevantFeatureTest must be fitted before transforming."
        if X.ndim == 2:
            return X[:, self.selected_indices]
        elif X.ndim == 3: # (H, W, D)
            return X[:, :, self.selected_indices]
        else:
            raise ValueError(f"Unsupported input dimension {X.ndim}")

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit on X, y and transform X."""
        self.fit(X, y)
        return self.transform(X)
