"""
End-to-End GUSL-Dehaze Pipeline.
Integrates:
  Module 1: Modified DCP with adaptive Omega Regressor
  Module 2: Multiscale Representation Learning (Saab + PixelHop + RFT + LNT)
  Module 3: Decision Learning with U-shaped Multiscale XGBoost Regressors
Reference: "GUSL-Dehaze: A Green U-Shaped Learning Approach to Image Dehazing"
"""

from typing import List, Optional, Tuple, Dict, Union
import os
import pickle
import numpy as np
import cv2

from config import GUSLConfig
from dcp.dcp_model import DCPModel
from dcp.omega_regressor import OmegaRegressor
from representation.pixelhop import PixelHop
from representation.rft import RelevantFeatureTest
from representation.lnt import LeastSquaresNormalTransform
from decision.u_xgboost import UXGBoostHierarchy

class GUSLDehazePipeline:
    """
    Complete GUSL-Dehaze pipeline implementing feed-forward Green Learning.
    Transparent, non-neural, and lightweight.
    """

    def __init__(self, config: Optional[GUSLConfig] = None):
        self.config = config or GUSLConfig()
        # Module 1
        self.dcp_model = DCPModel(self.config.dcp)
        self.omega_regressor = OmegaRegressor(self.config.omega)
        # Module 2
        self.pixelhop = PixelHop(self.config.saab)
        # Feature selection (RFT) and generation (LNT) per scale
        self.rft_units: Dict[int, RelevantFeatureTest] = {}
        self.lnt_units: Dict[int, LeastSquaresNormalTransform] = {}
        # Module 3
        self.decision_u = UXGBoostHierarchy(self.config.uxg)
        self.is_fitted = False

    def _extract_physics_features(self, hazy_img: np.ndarray, dcp_img: np.ndarray, t_map: np.ndarray, scale: int) -> np.ndarray:
        """
        Extract physics-aware features at resolution scale (scale x scale):
        - Hazy RGB (3 channels)
        - DCP scene radiance J (3 channels)
        - Transmission map t (1 channel)
        - Difference hazy - DCP (3 channels)
        - Normalized luminance difference (1 channel)
        Total: 11 channels.
        """
        h_s = cv2.resize(hazy_img, (scale, scale), interpolation=cv2.INTER_LINEAR)
        d_s = cv2.resize(dcp_img, (scale, scale), interpolation=cv2.INTER_LINEAR)
        t_s = cv2.resize(t_map, (scale, scale), interpolation=cv2.INTER_LINEAR)[:, :, np.newaxis]
        diff = h_s - d_s
        lum_diff = (np.mean(h_s, axis=2) - np.mean(d_s, axis=2))[:, :, np.newaxis]

        feat_tensor = np.concatenate([h_s, d_s, t_s, diff, lum_diff], axis=-1)
        return feat_tensor.reshape(-1, feat_tensor.shape[-1]).astype(np.float32)

    def fit(
        self,
        hazy_images: List[np.ndarray],
        clear_images: List[np.ndarray],
        gt_betas: Optional[List[float]] = None,
        max_samples_per_scale: int = 50000
    ) -> "GUSLDehazePipeline":
        """
        Fit all three modules in a feed-forward manner.
        Args:
            hazy_images: List of hazy RGB images, float32 in [0, 1]
            clear_images: List of clear ground truth RGB images, float32 in [0, 1]
            gt_betas: Optional ground truth scattering coefficients for omega training
            max_samples_per_scale: Maximum pixel samples per scale for training XGBoost
        """
        num_images = len(hazy_images)
        assert num_images == len(clear_images), "Hazy and clear image counts must match."

        # Pre-process all images to canonical size (256x256)
        canonical = self.config.img_size
        hazy_256 = [cv2.resize(img, (canonical, canonical)) for img in hazy_images]
        clear_256 = [cv2.resize(img, (canonical, canonical)) for img in clear_images]

        print("=== Step 1: Fitting Module 1 (Omega Regressor) ===")
        if gt_betas is not None and len(gt_betas) == num_images:
            # Map beta -> optimal omega (higher beta implies heavier haze -> higher omega)
            target_omegas = np.clip(0.65 + 0.30 * (np.array(gt_betas) / (np.max(gt_betas) + 1e-5)), 0.50, 0.98)
            self.omega_regressor.fit(hazy_256, target_omegas)
        else:
            # Fit on empirical dark-channel based targets
            target_omegas = []
            for img in hazy_256:
                dark = self.dcp_model.compute_dark_channel(img)
                # higher dark mean -> higher haze -> higher omega
                target_omegas.append(float(np.clip(0.70 + 0.28 * np.mean(dark), 0.50, 0.98)))
            self.omega_regressor.fit(hazy_256, np.array(target_omegas, dtype=np.float32))

        print("=== Step 2: Computing Preliminary DCP Dehazing ===")
        dcp_results = []
        for img in hazy_256:
            omega = float(self.omega_regressor.predict(img))
            J, t, A = self.dcp_model.dehaze(img, omega=omega)
            dcp_results.append((J, t))

        print("=== Step 3: Fitting Module 2 (PixelHop Representation Learning) ===")
        # Fit PixelHop on hazy images
        self.pixelhop.fit(hazy_256[:min(500, len(hazy_256))], max_patches_per_img=300)

        # Multi-scale representations: scales [32, 64, 128, 256]
        # PixelHop hops output: Hop3 (32x32), Hop2 (64x64), Hop1 (128x128)
        # For scale 256: use raw image patches / hop0 features
        scales = self.decision_u.scales

        print("=== Step 4: Fitting RFT and LNT Feature Transforms ===")
        # Collect representations per scale across training set
        scale_repr_dict: Dict[int, List[np.ndarray]] = {s: [] for s in scales}
        scale_target_dict: Dict[int, List[np.ndarray]] = {s: [] for s in scales}

        for idx, img in enumerate(hazy_256):
            gt = clear_256[idx]
            hop_feats = self.pixelhop.extract_multihop_features(img)
            # Hop 1: 128x128, Hop 2: 64x64, Hop 3: 32x32
            hop_dict = {
                32: hop_feats[2],
                64: hop_feats[1],
                128: hop_feats[0],
                256: img # raw input at finest level
            }
            for s in scales:
                scale_repr_dict[s].append(hop_dict[s])
                scale_target_dict[s].append(cv2.resize(gt, (s, s)))

        for s in scales:
            print(f"  Fitting RFT and LNT at resolution {s}x{s}...")
            # Sample representations for RFT & LNT
            flat_repr = []
            flat_tgt = []
            for i in range(num_images):
                r_map = scale_repr_dict[s][i]
                t_map = scale_target_dict[s][i]
                flat_repr.append(r_map.reshape(-1, r_map.shape[-1]))
                flat_tgt.append(t_map.reshape(-1, 3))

            all_repr = np.concatenate(flat_repr, axis=0)
            all_tgt = np.concatenate(flat_tgt, axis=0)

            # Subsample for fit
            if len(all_repr) > 15000:
                sub_idx = np.random.choice(len(all_repr), 15000, replace=False)
                train_repr = all_repr[sub_idx]
                train_tgt = all_tgt[sub_idx]
            else:
                train_repr = all_repr
                train_tgt = all_tgt

            # RFT selection
            rft = RelevantFeatureTest(self.config.rft, top_k=min(self.config.rft.top_k_features, train_repr.shape[-1]))
            selected_l1 = rft.fit_transform(train_repr, train_tgt[:, 0]) # RFT on target intensity
            self.rft_units[s] = rft

            # LNT generation on Level 1 features
            lnt = LeastSquaresNormalTransform(self.config.lnt)
            lnt.fit(selected_l1, train_tgt)
            self.lnt_units[s] = lnt

        print("=== Step 5: Fitting Module 3 (U-shaped XGBoost Decision Learning) ===")
        # Forward pass up the U-hierarchy
        # Coarsest (32x32) up to finest (256x256)
        current_predictions = []
        for i in range(num_images):
            # Baseline at coarsest scale is downsampled DCP scene radiance
            J, _ = dcp_results[i]
            current_predictions.append(cv2.resize(J, (scales[0], scales[0])))

        for s_idx, s in enumerate(scales):
            print(f"  Training XGBoost regressors at scale {s}x{s}...")
            level = self.decision_u.levels[s]

            sampled_phys = []
            sampled_repr = []
            sampled_res = []

            for i in range(num_images):
                img = hazy_256[i]
                gt = clear_256[i]
                J, t = dcp_results[i]

                # Current baseline
                if s_idx == 0:
                    baseline = cv2.resize(J, (s, s))
                else:
                    baseline = cv2.resize(current_predictions[i], (s, s))

                gt_s = cv2.resize(gt, (s, s))
                res = gt_s - baseline # Target residual

                # Extract physics features
                phys_f = self._extract_physics_features(img, J, t, s)

                # Extract representation features: RFT (Level 1) + LNT (Level 2)
                raw_repr = scale_repr_dict[s][i]
                flat_raw = raw_repr.reshape(-1, raw_repr.shape[-1])
                l1_feat = self.rft_units[s].transform(flat_raw)
                l2_feat = self.lnt_units[s].transform(l1_feat)
                repr_f = np.concatenate([l1_feat, l2_feat], axis=-1)

                sampled_phys.append(phys_f)
                sampled_repr.append(repr_f)
                sampled_res.append(res.reshape(-1, 3))

            all_phys = np.concatenate(sampled_phys, axis=0)
            all_repr = np.concatenate(sampled_repr, axis=0)
            all_res = np.concatenate(sampled_res, axis=0)

            # Subsample for training XGBoost
            if len(all_phys) > max_samples_per_scale:
                sub_idx = np.random.choice(len(all_phys), max_samples_per_scale, replace=False)
                train_phys = all_phys[sub_idx]
                train_repr = all_repr[sub_idx]
                train_res = all_res[sub_idx]
            else:
                train_phys = all_phys
                train_repr = all_repr
                train_res = all_res

            level.fit(train_phys, train_repr, train_res)

            # Update predictions for current scale
            new_predictions = []
            for i in range(num_images):
                if s_idx == 0:
                    baseline = cv2.resize(dcp_results[i][0], (s, s))
                else:
                    baseline = cv2.resize(current_predictions[i], (s, s))

                pred_res = level.predict_residual(sampled_phys[i], sampled_repr[i])
                pred_s = np.clip(baseline + pred_res.reshape(s, s, 3), 0.0, 1.0)
                new_predictions.append(pred_s)
            current_predictions = new_predictions

        self.is_fitted = True
        print("=== GUSL-Dehaze Training Complete! ===")
        return self

    def dehaze(self, hazy_img: np.ndarray) -> np.ndarray:
        """
        Dehaze a single RGB image.
        Args:
            hazy_img: Input hazy image, RGB, float32 in [0, 1]
        Returns:
            dehazed_img: Restored dehazed image, RGB, float32 in [0, 1]
        """
        orig_h, orig_w = hazy_img.shape[:2]
        canonical = self.config.img_size
        img_256 = cv2.resize(hazy_img, (canonical, canonical), interpolation=cv2.INTER_LINEAR)

        # 1. Module 1: Modified DCP
        omega = float(self.omega_regressor.predict(img_256))
        J_dcp, t_map, A = self.dcp_model.dehaze(img_256, omega=omega)

        if not self.is_fitted:
            # Fallback to modified DCP scene radiance if Decision Learning not fitted
            return cv2.resize(J_dcp, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # 2. Module 2: Multiscale Representation
        hop_feats = self.pixelhop.extract_multihop_features(img_256)
        hop_dict = {
            32: hop_feats[2],
            64: hop_feats[1],
            128: hop_feats[0],
            256: img_256
        }

        # 3. Module 3: U-shaped Decision Learning
        scales = self.decision_u.scales
        curr_pred = None

        for s_idx, s in enumerate(scales):
            level = self.decision_u.levels[s]
            if s_idx == 0:
                baseline = cv2.resize(J_dcp, (s, s), interpolation=cv2.INTER_LINEAR)
            else:
                baseline = cv2.resize(curr_pred, (s, s), interpolation=cv2.INTER_LINEAR)

            phys_f = self._extract_physics_features(img_256, J_dcp, t_map, s)

            raw_repr = hop_dict[s]
            flat_raw = raw_repr.reshape(-1, raw_repr.shape[-1])
            l1_feat = self.rft_units[s].transform(flat_raw)
            l2_feat = self.lnt_units[s].transform(l1_feat)
            repr_f = np.concatenate([l1_feat, l2_feat], axis=-1)

            pred_res = level.predict_residual(phys_f, repr_f)
            curr_pred = np.clip(baseline + pred_res.reshape(s, s, 3), 0.0, 1.0)

        # Resize to original dimensions
        dehazed_final = cv2.resize(curr_pred, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(dehazed_final, 0.0, 1.0).astype(np.float32)

    def save(self, file_path: str):
        """Save pipeline to disk."""
        parent_dir = os.path.dirname(file_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(file_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, file_path: str) -> "GUSLDehazePipeline":
        """Load trained pipeline from disk."""
        with open(file_path, "rb") as f:
            return pickle.load(f)
