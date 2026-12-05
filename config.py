"""
Configuration and Hyperparameters for GUSL-Dehaze.
Reference: "GUSL-Dehaze: A Green U-Shaped Learning Approach to Image Dehazing"
(Movaheddrad et al., 2025)
"""

from dataclasses import dataclass, field
from typing import List, Tuple

@dataclass
class DCPConfig:
    """Hyperparameters for Modified Dark Channel Prior (Module 1)."""
    patch_size: int = 15            # Neighborhood window Omega size (15x15)
    default_omega: float = 0.95     # Fallback haze removal factor in (0, 1]
    t0: float = 0.1                 # Lower bound on transmission map
    top_k_ratio: float = 0.001      # Ratio of brightest pixels (1/k) for airlight estimation
    guided_radius: int = 40         # Guided filter window radius
    guided_eps: float = 1e-3        # Guided filter regularization parameter

@dataclass
class OmegaRegressorConfig:
    """Hyperparameters for Random Forest predicting adaptive omega."""
    n_estimators: int = 100
    max_depth: int = 12
    min_samples_split: int = 5
    random_state: int = 42

@dataclass
class SaabConfig:
    """Hyperparameters for Saab transform and PixelHop (Module 2)."""
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 3, 3])  # Kernel size per hop
    energy_threshold: float = 0.99                                      # Energy retention ratio for PCA
    max_components_per_hop: List[int] = field(default_factory=lambda: [16, 32, 48])
    pool_size: int = 2
    pool_stride: int = 2

@dataclass
class RFTConfig:
    """Hyperparameters for Relevant Feature Test (RFT)."""
    num_thresholds: int = 16        # Number of candidate split thresholds per feature
    top_k_features: int = 16        # Number of retained most predictive features per hop
    sample_size: int = 10000        # Subsample count for fast threshold evaluation

@dataclass
class LNTConfig:
    """Hyperparameters for Least-Squares Normal Transform (LNT)."""
    num_superclasses: int = 8       # Number of semantic/clustering categories (m)
    reg_lambda: float = 1e-4        # Tikhonov regularization for (X X^T + lambda I)^-1
    top_lnt_features: int = 16      # Subsets of LNT features to retain via trees

@dataclass
class UXGBoostConfig:
    """Hyperparameters for Multiscale U-shaped XGBoost regressors (Module 3)."""
    scales: List[int] = field(default_factory=lambda: [32, 64, 128, 256]) # Multi-scale resolutions
    n_estimators: int = 100
    max_depth: int = 6
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    random_state: int = 42
    n_jobs: int = -1

@dataclass
class CrossScaleGridConfig:
    """Configuration for Green Cross-Scale Interaction Grid (Green-CSIG)."""
    enabled: bool = True
    scales: List[int] = field(default_factory=lambda: [32, 64, 128, 256])
    fusion_mode: str = "concat"         # "concat", "pca_project", or "weighted_add"
    pca_max_components: int = 32        # Components retained if fusion_mode == "pca_project"
    alpha_down: float = 1.0             # Scaling factor for top-down downsampled features
    beta_up: float = 1.0                # Scaling factor for bottom-up upsampled features

@dataclass
class GUSLConfig:
    """Global configuration for GUSL-Dehaze."""
    img_size: int = 256             # Standard canonical image resolution (256x256)
    dcp: DCPConfig = field(default_factory=DCPConfig)
    omega: OmegaRegressorConfig = field(default_factory=OmegaRegressorConfig)
    saab: SaabConfig = field(default_factory=SaabConfig)
    rft: RFTConfig = field(default_factory=RFTConfig)
    lnt: LNTConfig = field(default_factory=LNTConfig)
    uxg: UXGBoostConfig = field(default_factory=UXGBoostConfig)
    grid: CrossScaleGridConfig = field(default_factory=CrossScaleGridConfig)
