"""
Saab (Subspace Approximation with Augmented Basis) Transform.
Implements DC/AC orthogonal decomposition and PCA on AC components with bias.
References:
- C.-C. J. Kuo et al., "Interpretable Convolutional Neural Networks via Feedforward Design," 2019.
- Y. Chen and C.-C. J. Kuo, "PixelHop: A Successive Subspace Learning (SSL) Method," 2020.
- "GUSL-Dehaze," Section III-B1.
"""

from typing import Optional, Tuple
import numpy as np

class SaabTransform:
    """
    Saab Transform Unit:
    1. Extracts patches of size (m, m, C) and flattens them into vectors v in R^D.
    2. Projects onto DC anchor u_0 = (1/sqrt(D)) * 1.
    3. Subtracts DC component: v_AC = v - (u_0^T v) * u_0.
    4. Computes PCA on v_AC to obtain orthonormal eigenvectors Phi.
    5. Adds non-negative bias d_l to ensure sign-positive representations.
    """

    def __init__(self, kernel_size: int = 3, energy_threshold: float = 0.99, max_components: Optional[int] = None):
        self.kernel_size = kernel_size
        self.energy_threshold = energy_threshold
        self.max_components = max_components
        self.u0: Optional[np.ndarray] = None           # DC vector, shape (D,)
        self.c0: float = 0.0                          # DC bias
        self.phi: Optional[np.ndarray] = None         # AC eigenvectors, shape (L, D)
        self.biases: Optional[np.ndarray] = None      # AC biases, shape (L,)
        self.is_fitted: bool = False

    def extract_patches(self, img_tensor: np.ndarray, stride: int = 1) -> np.ndarray:
        """
        Extract sliding window patches of shape (H_out, W_out, m * m * C) from image (H, W, C).
        Padding is applied to maintain spatial dimensions.
        """
        h, w, c = img_tensor.shape
        m = self.kernel_size
        pad_h = m // 2
        pad_w = m // 2
        padded = np.pad(img_tensor, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="reflect")

        out_h = (h - 1) // stride + 1
        out_w = (w - 1) // stride + 1
        patches = np.zeros((out_h, out_w, m * m * c), dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                y = i * stride
                x = j * stride
                patch = padded[y:y + m, x:x + m, :]
                patches[i, j, :] = patch.reshape(-1)

        return patches

    def fit(self, patches: np.ndarray) -> "SaabTransform":
        """
        Fit Saab transform on extracted patches.
        Args:
            patches: Array of shape (N, D) where D = m * m * C.
        """
        N, D = patches.shape
        # 1. DC anchor component
        u0 = np.ones((D,), dtype=np.float32) / np.sqrt(D)
        self.u0 = u0
        
        # Projection onto DC
        dc_proj = np.dot(patches, u0)  # Shape (N,)
        self.c0 = 0.0

        # 2. Subtract DC to isolate AC residual
        # v_AC = v - (u0^T v) * u0
        patches_ac = patches - np.outer(dc_proj, u0)

        # 3. PCA on AC residual
        # Compute covariance matrix
        cov = np.cov(patches_ac, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[cov]])

        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # Sort in descending order
        sort_idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sort_idx]
        eigenvectors = eigenvectors[:, sort_idx]

        # Filter out negligible/numerical artifact eigenvalues
        valid = eigenvalues > 1e-7
        eigenvalues = eigenvalues[valid]
        eigenvectors = eigenvectors[:, valid]

        if len(eigenvalues) == 0:
            # Fallback if patch variance is negligible
            L = 1
            self.phi = np.zeros((1, D), dtype=np.float32)
            self.phi[0, 0] = 1.0
            self.biases = np.zeros((1,), dtype=np.float32)
            self.is_fitted = True
            return self

        # Energy threshold selection
        total_energy = np.sum(eigenvalues)
        cumulative_energy = np.cumsum(eigenvalues) / (total_energy + 1e-12)
        k_energy = int(np.searchsorted(cumulative_energy, self.energy_threshold)) + 1

        L = min(k_energy, len(eigenvalues))
        if self.max_components is not None:
            L = min(L, self.max_components)
        L = max(1, L)

        selected_evecs = eigenvectors[:, :L] # Shape (D, L)
        self.phi = selected_evecs.T         # Shape (L, D)

        # 4. Compute biases to ensure positive features: d_l = -min(phi_l^T v_ac)
        ac_projections = np.dot(patches_ac, self.phi.T) # Shape (N, L)
        min_proj = np.min(ac_projections, axis=0)
        self.biases = np.where(min_proj < 0, -min_proj, 0.0).astype(np.float32)

        self.is_fitted = True
        return self

    def transform(self, patches: np.ndarray) -> np.ndarray:
        """
        Transform patches into DC + AC Saab representation.
        Args:
            patches: Array of shape (N, D)
        Returns:
            features: Array of shape (N, 1 + L)
        """
        assert self.is_fitted, "SaabTransform must be fitted before transforming."
        # DC projection
        dc = (np.dot(patches, self.u0) + self.c0)[:, np.newaxis] # (N, 1)

        # AC projection
        patches_ac = patches - np.outer(dc[:, 0], self.u0)
        ac = np.dot(patches_ac, self.phi.T) + self.biases[np.newaxis, :] # (N, L)

        return np.concatenate([dc, ac], axis=1).astype(np.float32)

    def transform_image(self, img: np.ndarray) -> np.ndarray:
        """
        Transform a single image of shape (H, W, C) into a feature tensor (H, W, 1 + L).
        """
        h, w, c = img.shape
        patches = self.extract_patches(img, stride=1)
        flat_patches = patches.reshape(-1, patches.shape[-1])
        feats = self.transform(flat_patches)
        return feats.reshape(h, w, -1)
