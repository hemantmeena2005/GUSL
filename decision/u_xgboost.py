"""
Multiscale U-shaped XGBoost Residual Regressors.
Predicts multiscale residuals hierarchically:
  Level 1 (32x32) -> Up-sample -> Level 2 (64x64) -> Up-sample -> Level 3 (128x128) -> Up-sample -> Level 4 (256x256).
At each level, two parallel XGBoost regressors handle different feature perspectives.
Reference: "GUSL-Dehaze," Section III-C, Figure 1, and Section IV.
"""

from typing import List, Dict, Optional, Tuple
import os
import pickle
import numpy as np
import cv2
import xgboost as xgb

from config import UXGBoostConfig

class UXGBoostLevel:
    """
    Dual-perspective XGBoost regressors at a specific resolution level ell.
    Performs channel-wise residual regression with two parallel trees:
    - Regressor A: Focuses on physics-aware & raw feature perspective
    - Regressor B: Focuses on representation learning (Saab + LNT) perspective
    Combined prediction: baseline + 0.5 * (res_A + res_B).
    """

    def __init__(self, scale: int, config: Optional[UXGBoostConfig] = None):
        self.scale = scale
        self.config = config or UXGBoostConfig()
        # 3 color channels (R, G, B), each having Regressor A and Regressor B
        self.regressors_a: Dict[int, xgb.XGBRegressor] = {}
        self.regressors_b: Dict[int, xgb.XGBRegressor] = {}
        for c in range(3):
            self.regressors_a[c] = xgb.XGBRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                reg_lambda=self.config.reg_lambda,
                reg_alpha=self.config.reg_alpha,
                random_state=self.config.random_state + c,
                n_jobs=self.config.n_jobs
            )
            self.regressors_b[c] = xgb.XGBRegressor(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                subsample=self.config.subsample,
                colsample_bytree=self.config.colsample_bytree,
                reg_lambda=self.config.reg_lambda,
                reg_alpha=self.config.reg_alpha,
                random_state=self.config.random_state + c + 10,
                n_jobs=self.config.n_jobs
            )
        self.is_fitted = False

    def fit(
        self,
        feat_physics: np.ndarray,
        feat_repr: np.ndarray,
        target_residuals: np.ndarray
    ) -> "UXGBoostLevel":
        """
        Fit regressors on residuals.
        Args:
            feat_physics: Array of shape (N, D_phys) - physics/raw perspective
            feat_repr: Array of shape (N, D_repr) - Saab/LNT representation perspective
            target_residuals: Array of shape (N, 3) - ground truth residual y - baseline
        """
        for c in range(3):
            y_c = target_residuals[:, c]
            self.regressors_a[c].fit(feat_physics, y_c)
            self.regressors_b[c].fit(feat_repr, y_c)
        self.is_fitted = True
        return self

    def predict_residual(
        self,
        feat_physics: np.ndarray,
        feat_repr: np.ndarray
    ) -> np.ndarray:
        """
        Predict residual for all 3 color channels.
        Returns array of shape (N, 3).
        """
        assert self.is_fitted, f"UXGBoostLevel at scale {self.scale} is not fitted."
        N = feat_physics.shape[0]
        residuals = np.zeros((N, 3), dtype=np.float32)
        for c in range(3):
            pred_a = self.regressors_a[c].predict(feat_physics)
            pred_b = self.regressors_b[c].predict(feat_repr)
            residuals[:, c] = 0.5 * (pred_a + pred_b)
        return residuals


class UXGBoostHierarchy:
    """
    Full Multiscale U-shaped Decision Learning architecture.
    Hierarchy over scales, e.g. [32, 64, 128, 256].
    """

    def __init__(self, config: Optional[UXGBoostConfig] = None):
        self.config = config or UXGBoostConfig()
        self.scales = sorted(self.config.scales)
        self.levels: Dict[int, UXGBoostLevel] = {
            scale: UXGBoostLevel(scale, self.config) for scale in self.scales
        }
        self.is_fitted = False

    @staticmethod
    def upsample_image(img: np.ndarray, target_scale: int) -> np.ndarray:
        """Bilinear up-sampling to target resolution."""
        if img.shape[0] == target_scale and img.shape[1] == target_scale:
            return img
        return cv2.resize(img, (target_scale, target_scale), interpolation=cv2.INTER_LINEAR)

    def save(self, file_path: str):
        """Save model hierarchy to disk."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, file_path: str) -> "UXGBoostHierarchy":
        """Load model hierarchy from disk."""
        with open(file_path, "rb") as f:
            return pickle.load(f)
