"""
Green Cross-Scale Interaction Grid (Green-CSIG) for Multi-Scale Image Dehazing.
Inspired by GridDehazeNet (Liu et al., ICCV 2019), but strictly redesigned for
Green Learning (feed-forward, interpretable, non-backpropagation, lightweight).

In baseline GUSL-Dehaze, multi-hop PixelHop/Saab representations operate in complete
spatial isolation:
  - Hop 1 (128x128): captures high-frequency local textures, lacks global scene depth.
  - Hop 2 (64x64):   captures intermediate structural boundaries.
  - Hop 3 (32x32):   captures coarse atmospheric illumination, lacks sharp edge anchors.

Green-CSIG organizes features into a multi-scale grid with bidirectional exchange:
  - Pass 1 (Top-Down): Downsamples fine edge maps into coarse streams to anchor structural boundaries.
  - Pass 2 (Bottom-Up): Upsamples global scene context into fine streams to guide localized dehazing.
Downstream Relevant Feature Test (RFT) automatically evaluates and selects the most
discriminative cross-scale features for U-XGBoost residual prediction.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import cv2
from sklearn.decomposition import PCA
from config import CrossScaleGridConfig

class GreenCrossScaleGrid:
    """
    Lightweight Green Cross-Scale Interaction Grid (Green-CSIG).
    Performs feedforward bidirectional inter-scale feature exchange across
    high-, medium-, and low-resolution representation streams.
    """

    def __init__(self, config: Optional[CrossScaleGridConfig] = None):
        self.config = config or CrossScaleGridConfig()
        self.pca_projectors: Dict[int, PCA] = {}
        self.is_fitted: bool = False

    @staticmethod
    def _downsample(feat: np.ndarray, target_size: int) -> np.ndarray:
        """Area-weighted spatial downsampling with anti-aliasing."""
        if feat.shape[0] == target_size and feat.shape[1] == target_size:
            return feat
        return cv2.resize(feat, (target_size, target_size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _upsample(feat: np.ndarray, target_size: int) -> np.ndarray:
        """Bilinear spatial upsampling for context broadcasting."""
        if feat.shape[0] == target_size and feat.shape[1] == target_size:
            return feat
        return cv2.resize(feat, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    def interact(self, hop_feats: List[np.ndarray], img_256: Optional[np.ndarray] = None) -> Dict[int, np.ndarray]:
        """
        Execute bidirectional grid interaction on extracted multi-hop features.
        
        Args:
            hop_feats: List of feature maps from PixelHop cascade:
                       hop_feats[0]: Hop 1 (128x128 x C1)
                       hop_feats[1]: Hop 2 (64x64 x C2)
                       hop_feats[2]: Hop 3 (32x32 x C3)
            img_256:   Optional canonical hazy image (256x256 x 3)
            
        Returns:
            enriched_maps: Dictionary mapping resolution s in {32, 64, 128, 256} to
                           enriched multi-scale feature tensors.
        """
        f1_128 = hop_feats[0]   # (128, 128, C1)
        f2_64  = hop_feats[1]   # (64, 64, C2)
        f3_32  = hop_feats[2]   # (32, 32, C3)

        # -------------------------------------------------------------
        # PASS 1: TOP-DOWN DETAIL INJECTION (Fine -> Medium -> Coarse)
        # Structural edge maps are downsampled into deeper layers
        # -------------------------------------------------------------
        # 128 -> 64
        f1_to_64 = self._downsample(f1_128, 64) * self.config.alpha_down
        f2_pass1 = np.concatenate([f2_64, f1_to_64], axis=-1)

        # 64 -> 32
        f2_to_32 = self._downsample(f2_pass1, 32) * self.config.alpha_down
        f3_pass1 = np.concatenate([f3_32, f2_to_32], axis=-1)

        # -------------------------------------------------------------
        # PASS 2: BOTTOM-UP CONTEXT INJECTION (Coarse -> Medium -> Fine)
        # Global scene illumination & atmospheric veil broadcast to fine layers
        # -------------------------------------------------------------
        # 32 -> 64
        f3_to_64 = self._upsample(f3_pass1, 64) * self.config.beta_up
        f2_pass2 = np.concatenate([f2_pass1, f3_to_64], axis=-1)

        # 64 -> 128
        f2_to_128 = self._upsample(f2_pass2, 128) * self.config.beta_up
        f1_pass2 = np.concatenate([f1_128, f2_to_128], axis=-1)

        # 128 -> 256 (if canonical image provided)
        if img_256 is not None:
            f1_to_256 = self._upsample(f1_pass2, 256) * self.config.beta_up
            f0_pass2 = np.concatenate([img_256, f1_to_256], axis=-1)
        else:
            f0_pass2 = None

        raw_enriched = {
            32: f3_pass1,
            64: f2_pass2,
            128: f1_pass2,
        }
        if f0_pass2 is not None:
            raw_enriched[256] = f0_pass2

        # Optional PCA Subspace Compression
        if self.config.fusion_mode == "pca_project" and self.is_fitted:
            compressed = {}
            for s, feat_map in raw_enriched.items():
                if s in self.pca_projectors:
                    h, w, c = feat_map.shape
                    flat = feat_map.reshape(-1, c)
                    proj = self.pca_projectors[s].transform(flat)
                    compressed[s] = proj.reshape(h, w, -1)
                else:
                    compressed[s] = feat_map
            return compressed

        return raw_enriched

    def fit(self, training_hop_feats: List[Tuple[List[np.ndarray], Optional[np.ndarray]]]):
        """
        Fit PCA projectors for unsupervised subspace alignment (if fusion_mode == 'pca_project').
        """
        if self.config.fusion_mode != "pca_project":
            self.is_fitted = True
            return self

        print("Fitting Green-CSIG PCA Subspace Projectors...")
        sample_by_scale: Dict[int, List[np.ndarray]] = {32: [], 64: [], 128: [], 256: []}

        for hops, img_256 in training_hop_feats[:min(100, len(training_hop_feats))]:
            raw = self.interact(hops, img_256)
            for s, feat in raw.items():
                flat = feat.reshape(-1, feat.shape[-1])
                idx = np.random.choice(len(flat), min(200, len(flat)), replace=False)
                sample_by_scale[s].append(flat[idx])

        for s, samples in sample_by_scale.items():
            if samples:
                X = np.concatenate(samples, axis=0)
                n_comp = min(self.config.pca_max_components, X.shape[-1], X.shape[0])
                pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=42)
                pca.fit(X)
                self.pca_projectors[s] = pca

        self.is_fitted = True
        return self
