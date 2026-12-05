"""
Guided Image Filter and Fast Guided Image Filter implementation.
Reference:
Kaiming He, Jian Sun, and Xiaoou Tang, "Guided Image Filtering," TPAMI 2012.
Kaiming He and Jian Sun, "Fast Guided Filter," arXiv:1505.00996, 2015.
"""

import numpy as np
import cv2

def box_filter(img: np.ndarray, r: int) -> np.ndarray:
    """Fast box/mean filter using OpenCV boxFilter."""
    ksize = (2 * r + 1, 2 * r + 1)
    return cv2.boxFilter(img, -1, ksize, borderType=cv2.BORDER_REFLECT)

def guided_filter_mono(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """
    Mono (single-channel) guided filter.
    Args:
        I: Guidance image (H, W), float32 in [0, 1]
        p: Filtering input image (H, W), float32 in [0, 1]
        r: Filter radius
        eps: Regularization parameter
    Returns:
        Filtered image q: (H, W), float32
    """
    mean_I = box_filter(I, r)
    mean_p = box_filter(p, r)
    corr_I = box_filter(I * I, r)
    corr_Ip = box_filter(I * p, r)

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = box_filter(a, r)
    mean_b = box_filter(b, r)

    q = mean_a * I + mean_b
    return q

def fast_guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float, s: int = 1) -> np.ndarray:
    """
    Fast guided image filter supporting 1D or 3D guidance image and arbitrary channels.
    Args:
        I: Guidance image, shape (H, W) or (H, W, 3), float32 in [0, 1]
        p: Filtering input, shape (H, W) or (H, W, C), float32
        r: Radius of guided filter
        eps: Regularization parameter (e.g. 1e-3)
        s: Subsampling ratio (s=1 for exact standard guided filter)
    Returns:
        Filtered output q matching p's shape and dtype.
    """
    h, w = p.shape[:2]

    # Convert guidance image to grayscale if multi-channel for transmission map refinement
    if I.ndim == 3 and I.shape[2] == 3:
        I_mono = cv2.cvtColor(I.astype(np.float32), cv2.COLOR_RGB2GRAY)
    elif I.ndim == 3 and I.shape[2] == 1:
        I_mono = I[:, :, 0]
    else:
        I_mono = I

    # If sub-sampling is requested:
    if s > 1:
        h_sub, w_sub = int(round(h / s)), int(round(w / s))
        I_sub = cv2.resize(I_mono, (w_sub, h_sub), interpolation=cv2.INTER_NEAREST)
        r_sub = max(1, int(round(r / s)))

        if p.ndim == 2:
            p_sub = cv2.resize(p, (w_sub, h_sub), interpolation=cv2.INTER_NEAREST)
            mean_I = box_filter(I_sub, r_sub)
            mean_p = box_filter(p_sub, r_sub)
            corr_I = box_filter(I_sub * I_sub, r_sub)
            corr_Ip = box_filter(I_sub * p_sub, r_sub)

            var_I = corr_I - mean_I * mean_I
            cov_Ip = corr_Ip - mean_I * mean_p

            a = cov_Ip / (var_I + eps)
            b = mean_p - a * mean_I

            mean_a = box_filter(a, r_sub)
            mean_b = box_filter(b, r_sub)

            mean_a_up = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
            mean_b_up = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

            q = mean_a_up * I_mono + mean_b_up
            return q.astype(p.dtype)
        else:
            channels = [fast_guided_filter(I, p[:, :, c], r, eps, s) for c in range(p.shape[2])]
            return np.stack(channels, axis=-1)

    # Standard scale (s == 1)
    if p.ndim == 2:
        return guided_filter_mono(I_mono, p, r, eps).astype(p.dtype)
    else:
        channels = [guided_filter_mono(I_mono, p[:, :, c], r, eps) for c in range(p.shape[2])]
        return np.stack(channels, axis=-1).astype(p.dtype)
