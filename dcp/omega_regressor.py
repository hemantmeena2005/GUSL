"""
Adaptive Omega Regressor using Random Forest.
Predicts optimal haze removal factor omega in (0, 1] based on global statistics
in RGB and YUV color spaces.
Reference: "GUSL-Dehaze," Section III-A.
"""

from typing import List, Optional, Union
import os
import pickle
import numpy as np
import cv2
from sklearn.ensemble import RandomForestRegressor

from config import OmegaRegressorConfig

class OmegaRegressor:
    """
    Random Forest regressor predicting adaptive DCP parameter omega.
    Features: [mean, min, max, variance] for each channel across RGB and YUV spaces (24 features).
    """

    def __init__(self, config: Optional[OmegaRegressorConfig] = None):
        self.config = config or OmegaRegressorConfig()
        self.model = RandomForestRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            random_state=self.config.random_state
        )
        self.is_fitted = False

    @staticmethod
    def extract_features(img: np.ndarray) -> np.ndarray:
        """
        Extract 24-dimensional feature vector:
        RGB: [mean, min, max, var] * 3 = 12 features
        YUV: [mean, min, max, var] * 3 = 12 features
        Args:
            img: Image in RGB format, float32 in [0, 1], shape (H, W, 3)
        Returns:
            features: 1D array of shape (24,), float32
        """
        assert img.ndim == 3 and img.shape[2] == 3, "Input image must have 3 channels (RGB)"
        rgb_img = np.clip(img.astype(np.float32), 0.0, 1.0)
        
        # Convert RGB to YUV
        # Standard ITU-R BT.601 conversion:
        # Y = 0.299*R + 0.587*G + 0.114*B
        # U = -0.14713*R - 0.28886*G + 0.436*B + 0.5
        # V = 0.615*R - 0.51499*G - 0.10001*B + 0.5
        yuv_img = cv2.cvtColor((rgb_img * 255.0).astype(np.uint8), cv2.COLOR_RGB2YUV).astype(np.float32) / 255.0

        features = []
        # Extract stats from RGB
        for c in range(3):
            ch = rgb_img[:, :, c]
            features.extend([
                float(np.mean(ch)),
                float(np.min(ch)),
                float(np.max(ch)),
                float(np.var(ch))
            ])

        # Extract stats from YUV
        for c in range(3):
            ch = yuv_img[:, :, c]
            features.extend([
                float(np.mean(ch)),
                float(np.min(ch)),
                float(np.max(ch)),
                float(np.var(ch))
            ])

        return np.array(features, dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OmegaRegressor":
        """
        Fit Random Forest regressor on extracted features.
        Args:
            X: Feature matrix of shape (N, 24) or list of images
            y: Target omega values of shape (N,), values in (0, 1]
        """
        if isinstance(X, list) or (isinstance(X, np.ndarray) and X.ndim == 4):
            X = np.stack([self.extract_features(img) for img in X], axis=0)

        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, img_or_feat: Union[np.ndarray, List[np.ndarray]]) -> Union[float, np.ndarray]:
        """
        Predict omega for one or multiple images/features.
        If not fitted, uses an empirical physics-based heuristic mapping.
        """
        if not self.is_fitted:
            # Empirical fallback: heavier haze (higher dark channel min/mean) -> higher omega
            if isinstance(img_or_feat, np.ndarray) and img_or_feat.ndim == 3:
                # Heuristic estimation: darker images / lower minimums have less haze -> lower omega
                feat = self.extract_features(img_or_feat)
                y_mean = feat[12] # Y mean
                y_var = feat[15]  # Y var
                # Low variance & high mean indicates strong fog/haze
                omega = 0.70 + 0.25 * float(np.clip(y_mean / (y_var + 0.1), 0.0, 1.0))
                return float(np.clip(omega, 0.50, 0.98))
            elif isinstance(img_or_feat, np.ndarray) and img_or_feat.ndim == 1:
                return 0.90
            else:
                return np.full(len(img_or_feat), 0.90, dtype=np.float32)

        if isinstance(img_or_feat, np.ndarray) and img_or_feat.ndim == 3:
            feat = self.extract_features(img_or_feat).reshape(1, -1)
            pred = self.model.predict(feat)[0]
            return float(np.clip(pred, 0.10, 0.99))
        elif isinstance(img_or_feat, np.ndarray) and img_or_feat.ndim == 1:
            pred = self.model.predict(img_or_feat.reshape(1, -1))[0]
            return float(np.clip(pred, 0.10, 0.99))
        elif isinstance(img_or_feat, list) or (isinstance(img_or_feat, np.ndarray) and img_or_feat.ndim == 4):
            feats = np.stack([self.extract_features(img) if img.ndim == 3 else img for img in img_or_feat], axis=0)
            preds = self.model.predict(feats)
            return np.clip(preds, 0.10, 0.99)
        else:
            preds = self.model.predict(img_or_feat)
            return np.clip(preds, 0.10, 0.99)

    def save(self, file_path: str):
        """Save trained model to file."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump({"model": self.model, "is_fitted": self.is_fitted}, f)

    def load(self, file_path: str):
        """Load trained model from file."""
        with open(file_path, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.is_fitted = data["is_fitted"]
        return self
