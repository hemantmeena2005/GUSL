"""
Classical and Modified Dark Channel Prior (DCP) pipeline.
References:
- K. He, J. Sun, and X. Tang, "Single Image Haze Removal Using Dark Channel Prior," TPAMI 2010.
- Movaheddrad et al., "GUSL-Dehaze," Section III-A.
"""

from typing import Tuple, Optional
import numpy as np
import cv2

from config import DCPConfig
from dcp.guided_filter import fast_guided_filter

class DCPModel:
    """
    Classical & Modified Dark Channel Prior (DCP) Dehazing Model.
    Performs dark channel computation, atmospheric light estimation,
    transmission estimation with guided filtering, and scene radiance recovery.
    """

    def __init__(self, config: Optional[DCPConfig] = None):
        self.config = config or DCPConfig()

    def compute_dark_channel(self, img: np.ndarray, patch_size: Optional[int] = None) -> np.ndarray:
        """
        Compute dark channel: J_dark(x) = min_{c in {r,g,b}} (min_{y in Omega(x)} J^c(y)).
        Args:
            img: Image in RGB format, float32 in [0, 1], shape (H, W, 3) or (H, W)
            patch_size: Window size for local minimum.
        Returns:
            dark_channel: 2D array of shape (H, W), float32 in [0, 1]
        """
        wsize = patch_size or self.config.patch_size
        if img.ndim == 3:
            min_channel = np.min(img, axis=2)
        else:
            min_channel = img

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (wsize, wsize))
        dark_channel = cv2.erode(min_channel.astype(np.float32), kernel)
        return dark_channel

    def estimate_atmospheric_light(
        self,
        img: np.ndarray,
        dark_channel: Optional[np.ndarray] = None,
        top_k_ratio: Optional[float] = None
    ) -> np.ndarray:
        """
        Estimate atmospheric light A = (A^r, A^g, A^b).
        Identifies top 1/k percentage brightest pixels in the dark channel,
        then picks the pixel with the highest intensity in the input image.
        Args:
            img: Input hazy RGB image, float32 in [0, 1], shape (H, W, 3)
            dark_channel: Precomputed dark channel, shape (H, W)
            top_k_ratio: Fraction of top pixels (e.g. 0.001 = 0.1%)
        Returns:
            A: Atmospheric light vector, shape (3,), float32 in [0, 1]
        """
        ratio = top_k_ratio or self.config.top_k_ratio
        if dark_channel is None:
            dark_channel = self.compute_dark_channel(img)

        h, w = dark_channel.shape
        num_pixels = h * w
        num_brightest = max(1, int(num_pixels * ratio))

        # Flatten and find indices of top 1/k pixels in dark channel
        flat_dark = dark_channel.reshape(-1)
        flat_img = img.reshape(-1, 3)

        bright_indices = np.argpartition(flat_dark, -num_brightest)[-num_brightest:]
        bright_pixels = flat_img[bright_indices]

        # In the candidate set, find pixel with highest total intensity (sum/max across channels)
        candidate_intensities = np.sum(bright_pixels, axis=1)
        best_idx = np.argmax(candidate_intensities)
        A = bright_pixels[best_idx].copy()

        # Prevent division by zero or extreme darkness in A
        A = np.clip(A, 1e-3, 1.0)
        return A.astype(np.float32)

    def estimate_transmission(
        self,
        img: np.ndarray,
        A: np.ndarray,
        omega: Optional[float] = None,
        patch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Estimate rough transmission map:
        t_tilde(x) = 1 - omega * min_{c} (min_{y in Omega(x)} (I^c(y) / A^c)).
        Args:
            img: Input hazy image, shape (H, W, 3), float32 in [0, 1]
            A: Atmospheric light, shape (3,)
            omega: Haze removal factor, float in (0, 1]
            patch_size: Neighborhood window size
        Returns:
            t_tilde: Initial raw transmission map, shape (H, W)
        """
        w = omega if omega is not None else self.config.default_omega
        normalized_img = img / A[np.newaxis, np.newaxis, :]
        dark_normalized = self.compute_dark_channel(normalized_img, patch_size=patch_size)
        t_tilde = 1.0 - w * dark_normalized
        return np.clip(t_tilde, 0.0, 1.0).astype(np.float32)

    def refine_transmission(
        self,
        img: np.ndarray,
        t_tilde: np.ndarray,
        radius: Optional[int] = None,
        eps: Optional[float] = None
    ) -> np.ndarray:
        """
        Refine transmission map using guided image filter to preserve edges.
        Args:
            img: Guidance image (H, W, 3), float32
            t_tilde: Coarse transmission map (H, W), float32
            radius: Filter radius
            eps: Regularization parameter
        Returns:
            t: Refined transmission map (H, W), float32
        """
        r = radius or self.config.guided_radius
        e = eps or self.config.guided_eps
        t = fast_guided_filter(img, t_tilde, r, e)
        return np.clip(t, 0.0, 1.0).astype(np.float32)

    def recover_radiance(
        self,
        img: np.ndarray,
        A: np.ndarray,
        t: np.ndarray,
        t0: Optional[float] = None
    ) -> np.ndarray:
        """
        Recover scene radiance J(x) = (I(x) - A) / max(t(x), t0) + A.
        Args:
            img: Input hazy image (H, W, 3), float32 in [0, 1]
            A: Atmospheric light (3,)
            t: Transmission map (H, W), float32
            t0: Lower bound on transmission map to avoid noise amplification
        Returns:
            J: Restored image (H, W, 3), float32 in [0, 1]
        """
        threshold = t0 if t0 is not None else self.config.t0
        t_bounded = np.maximum(t, threshold)[:, :, np.newaxis]
        J = (img - A[np.newaxis, np.newaxis, :]) / t_bounded + A[np.newaxis, np.newaxis, :]
        return np.clip(J, 0.0, 1.0).astype(np.float32)

    def dehaze(
        self,
        img: np.ndarray,
        omega: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full modified DCP dehazing step.
        Args:
            img: Input hazy image (H, W, 3), float32 in [0, 1]
            omega: Optional adaptive omega (from omega_regressor)
        Returns:
            J: Dehazed preliminary scene radiance (H, W, 3)
            t: Refined transmission map (H, W)
            A: Estimated atmospheric light (3,)
        """
        dark = self.compute_dark_channel(img)
        A = self.estimate_atmospheric_light(img, dark)
        t_tilde = self.estimate_transmission(img, A, omega=omega)
        t = self.refine_transmission(img, t_tilde)
        J = self.recover_radiance(img, A, t)
        return J, t, A
