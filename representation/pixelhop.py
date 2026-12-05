"""
PixelHop Cascaded Multi-Hop Feature Extractor.
Cascades successive Saab transform units followed by max pooling to build
hierarchical multi-scale representation.
Reference: "GUSL-Dehaze," Section III-B1 and Figure 1.
"""

from typing import List, Optional, Tuple
import numpy as np
import cv2

from config import SaabConfig
from representation.saab import SaabTransform

class PixelHop:
    """
    Cascaded Multi-Hop Feature Extractor.
    Extracts multi-scale representations at successive hops:
    Input (256x256) -> Hop 1 (Saab + MaxPool) -> 128x128
                    -> Hop 2 (Saab + MaxPool) -> 64x64
                    -> Hop 3 (Saab + MaxPool) -> 32x32
    """

    def __init__(self, config: Optional[SaabConfig] = None):
        self.config = config or SaabConfig()
        self.hops: List[SaabTransform] = []
        for i, k_size in enumerate(self.config.kernel_sizes):
            max_comp = (
                self.config.max_components_per_hop[i]
                if i < len(self.config.max_components_per_hop)
                else None
            )
            self.hops.append(
                SaabTransform(
                    kernel_size=k_size,
                    energy_threshold=self.config.energy_threshold,
                    max_components=max_comp
                )
            )
        self.is_fitted = False

    @staticmethod
    def max_pool_2d(feat_map: np.ndarray, pool_size: int = 2, stride: int = 2) -> np.ndarray:
        """Apply 2D spatial max-pooling along H and W."""
        h, w, c = feat_map.shape
        out_h = h // stride
        out_w = w // stride

        # Reshape for vectorized block max pooling
        cropped = feat_map[:out_h * stride, :out_w * stride, :]
        reshaped = cropped.reshape(out_h, stride, out_w, stride, c)
        pooled = np.max(reshaped, axis=(1, 3))
        return pooled.astype(np.float32)

    def fit(self, images: List[np.ndarray], max_patches_per_img: int = 500) -> "PixelHop":
        """
        Fit all cascaded PixelHop units feed-forwardly using training images.
        Args:
            images: List of RGB images, shape (H, W, 3), float32
            max_patches_per_img: Number of random spatial patches sampled per image to train PCA
        """
        current_maps = [img.copy() for img in images]

        for hop_idx, saab_unit in enumerate(self.hops):
            sampled_patches = []
            for img in current_maps:
                h, w, c = img.shape
                patches = saab_unit.extract_patches(img)
                flat_patches = patches.reshape(-1, patches.shape[-1])

                if len(flat_patches) > max_patches_per_img:
                    idx = np.random.choice(len(flat_patches), max_patches_per_img, replace=False)
                    sampled_patches.append(flat_patches[idx])
                else:
                    sampled_patches.append(flat_patches)

            all_patches = np.concatenate(sampled_patches, axis=0)
            saab_unit.fit(all_patches)

            # Transform and pool current representations to feed the next hop
            next_maps = []
            for img in current_maps:
                transformed = saab_unit.transform_image(img)
                pooled = self.max_pool_2d(
                    transformed,
                    pool_size=self.config.pool_size,
                    stride=self.config.pool_stride
                )
                next_maps.append(pooled)
            current_maps = next_maps

        self.is_fitted = True
        return self

    def extract_multihop_features(self, img: np.ndarray) -> List[np.ndarray]:
        """
        Extract multiscale feature maps for a single image.
        Returns list of feature tensors at each hop:
        [Hop1 (e.g. 128x128), Hop2 (e.g. 64x64), Hop3 (e.g. 32x32)]
        """
        assert self.is_fitted, "PixelHop must be fitted before extracting features."
        feature_maps = []
        curr = img

        for saab_unit in self.hops:
            trans = saab_unit.transform_image(curr)
            pooled = self.max_pool_2d(
                trans,
                pool_size=self.config.pool_size,
                stride=self.config.pool_stride
            )
            feature_maps.append(pooled)
            curr = pooled

        return feature_maps
