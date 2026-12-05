"""
Training and Evaluation Script for GUSL-Dehaze.
Supports:
  1. RESIDE dataset subsets (OTS: Outdoor Training Set, ITS: Indoor Training Set)
  2. Custom paired datasets (hazy / clear directories)
  3. Synthetic smoke-test mode for instant verification of the entire pipeline
  4. Benchmark evaluation reporting PSNR, SSIM, and MSE
Reference: "GUSL-Dehaze," Section IV (Experiments) & Table II.
"""

import os
import sys
import glob
import json
import argparse
from collections import defaultdict
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2
from PIL import Image

from config import GUSLConfig
from pipeline import GUSLDehazePipeline
from pipeline_proposed import GUSLGridDehazePipeline

def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute PSNR between two images in [0, 1]."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))

def compute_ssim_channel(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute SSIM for single channel in [0, 1]."""
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2

    ksize = 11
    sigma = 1.5
    kernel = cv2.getGaussianKernel(ksize, sigma)
    window = np.outer(kernel, kernel.T)

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img1 * img1, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2 * img2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12)
    return float(np.mean(ssim_map))

def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute mean SSIM across RGB channels."""
    scores = [compute_ssim_channel(img1[:, :, c], img2[:, :, c]) for c in range(3)]
    return float(np.mean(scores))

def generate_synthetic_data(num_samples: int = 10, img_size: int = 256) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """
    Generate synthetic hazy/clear image pairs using Atmospheric Scattering Model:
      I(x) = J(x) * t(x) + A * (1 - t(x)), where t(x) = exp(-beta * d(x))
    """
    print(f"Generating {num_samples} synthetic image pairs ({img_size}x{img_size})...")
    np.random.seed(42)
    hazy_list = []
    clear_list = []
    betas = []

    for i in range(num_samples):
        # Create clear image with textures/gradients/shapes
        x = np.linspace(0, 1, img_size)
        y = np.linspace(0, 1, img_size)
        xx, yy = np.meshgrid(x, y)

        r = 0.5 + 0.3 * np.sin(4 * np.pi * xx) * np.cos(4 * np.pi * yy)
        g = 0.5 + 0.3 * np.sin(6 * np.pi * yy)
        b = 0.5 + 0.3 * np.cos(5 * np.pi * xx)
        clear = np.stack([r, g, b], axis=-1).astype(np.float32)
        clear = np.clip(clear, 0.0, 1.0)

        # Depth map with perspective gradient
        depth = 0.2 + 0.8 * yy + 0.1 * np.random.rand(img_size, img_size)
        depth = np.clip(depth, 0.1, 1.0)

        beta = float(np.random.uniform(0.5, 2.5))
        t = np.exp(-beta * depth)[:, :, np.newaxis]
        A = np.array([0.85, 0.90, 0.95], dtype=np.float32)

        # ASM equation
        hazy = clear * t + A * (1.0 - t)
        # Add slight sensor noise
        hazy += np.random.normal(0, 0.01, hazy.shape).astype(np.float32)
        hazy = np.clip(hazy, 0.0, 1.0)

        hazy_list.append(hazy)
        clear_list.append(clear)
        betas.append(beta)

    return hazy_list, clear_list, betas

def load_reside_pairs(
    data_dir: str,
    subset: str = "its",
    max_count: Optional[int] = None
) -> Tuple[List[np.ndarray], List[np.ndarray], Optional[List[float]]]:
    """
    Load image pairs from RESIDE dataset directory:
      Structure:
        data_dir/hazy/*.png
        data_dir/clear/*.png
    """
    hazy_paths = sorted(glob.glob(os.path.join(data_dir, "hazy", "*.*")))
    clear_dir = os.path.join(data_dir, "clear")

    if not hazy_paths:
        # Fallback to direct folder search
        hazy_paths = sorted(glob.glob(os.path.join(data_dir, "*_hazy.*")))

    if not hazy_paths:
        raise FileNotFoundError(f"No hazy images found in {data_dir}")

    if max_count is not None:
        hazy_paths = hazy_paths[:max_count]

    hazy_imgs = []
    clear_imgs = []
    betas = []

    for h_path in hazy_paths:
        base = os.path.basename(h_path)
        # RESIDE naming: e.g., '1400_3.png' or '1400_3_0.08.png'
        tokens = os.path.splitext(base)[0].split("_")
        clear_id = tokens[0]

        # Look for matching clear image
        clear_match = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = os.path.join(clear_dir, clear_id + ext)
            if os.path.exists(candidate):
                clear_match = candidate
                break

        if clear_match is None:
            continue

        h_img = cv2.imread(h_path)
        c_img = cv2.imread(clear_match)
        if h_img is None or c_img is None:
            continue

        h_rgb = cv2.cvtColor(h_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        c_rgb = cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        hazy_imgs.append(h_rgb)
        clear_imgs.append(c_rgb)

        # Parse beta if available in filename
        if len(tokens) >= 3:
            try:
                betas.append(float(tokens[2]))
            except ValueError:
                betas.append(1.0)
        else:
            betas.append(1.0)

    print(f"Loaded {len(hazy_imgs)} paired images from {data_dir}.")
    return hazy_imgs, clear_imgs, betas if len(betas) == len(hazy_imgs) else None


def load_reside_scene_split(
    data_dir: str,
    train_count: int = 1500,
    test_count: int = 100,
    seed: int = 42,
    manifest_path: str = "split_manifest.json",
    img_size: int = 256,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[np.ndarray], List[np.ndarray], List[float]]:
    """
    Scene-level train/test split for RESIDE-ITS to prevent data leakage.
    Groups hazy images by underlying clear_id, splits by clear_id with fixed seed,
    validates image dimensions/channels, and saves split_manifest.json.
    """
    hazy_paths = sorted(glob.glob(os.path.join(data_dir, "hazy", "*.*")))
    clear_dir = os.path.join(data_dir, "clear")
    if not hazy_paths:
        raise FileNotFoundError(f"No hazy images found in {os.path.join(data_dir, 'hazy')}")

    scene_groups: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
    seen_hazy = set()
    missing_clear = 0
    duplicates = 0

    for h_path in hazy_paths:
        base = os.path.basename(h_path)
        if base in seen_hazy:
            duplicates += 1
            continue
        seen_hazy.add(base)

        tokens = os.path.splitext(base)[0].split("_")
        clear_id = tokens[0]

        clear_match = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = os.path.join(clear_dir, clear_id + ext)
            if os.path.exists(candidate):
                clear_match = candidate
                break

        if clear_match is None:
            missing_clear += 1
            continue

        beta = 1.0
        if len(tokens) >= 3:
            try:
                beta = float(tokens[2])
            except ValueError:
                beta = 1.0

        scene_groups[clear_id].append((h_path, clear_match, beta))

    print(f"Dataset scan: {len(hazy_paths)} hazy files, {len(scene_groups)} unique scenes, "
          f"{missing_clear} missing clear pairs, {duplicates} duplicates.")

    rng = np.random.RandomState(seed)
    scene_ids = sorted(scene_groups.keys())
    rng.shuffle(scene_ids)

    train_records, test_records = [], []
    for sid in scene_ids:
        items = scene_groups[sid]
        if len(train_records) < train_count:
            train_records.extend(items)
        elif len(test_records) < test_count:
            test_records.extend(items)
        else:
            break

    train_records = train_records[:train_count]
    test_records = test_records[:test_count]

    def _load_records(records, label):
        h_list, c_list, b_list, valid_names = [], [], [], []
        invalid = 0
        for h_p, c_p, b_val in records:
            h_img = cv2.imread(h_p)
            c_img = cv2.imread(c_p)
            if h_img is None or c_img is None or h_img.ndim != 3 or c_img.ndim != 3 or h_img.shape[:2] != c_img.shape[:2]:
                invalid += 1
                continue
            if img_size:
                h_img = cv2.resize(h_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
                c_img = cv2.resize(c_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            h_list.append(cv2.cvtColor(h_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
            c_list.append(cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
            b_list.append(b_val)
            valid_names.append({"hazy": os.path.relpath(h_p, data_dir), "clear": os.path.relpath(c_p, data_dir)})
        if invalid > 0:
            print(f"Warning [{label}]: skipped {invalid} invalid/mismatched image pairs.")
        return h_list, c_list, b_list, valid_names

    tr_h, tr_c, tr_b, tr_names = _load_records(train_records, "train")
    te_h, te_c, te_b, te_names = _load_records(test_records, "test")

    manifest = {
        "seed": seed,
        "data_dir": data_dir,
        "train_count": len(tr_names),
        "test_count": len(te_names),
        "train": tr_names,
        "test": te_names,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved scene-level split manifest to {manifest_path} (train={len(tr_names)}, test={len(te_names)}).")
    return tr_h, tr_c, tr_b, te_h, te_c, te_b

def main():
    parser = argparse.ArgumentParser(description="GUSL-Dehaze Training and Evaluation")
    parser.add_argument("--data_dir", type=str, default="", help="Path to RESIDE or custom dataset folder")
    parser.add_argument("--subset", type=str, default="its", choices=["its", "ots", "custom"], help="Dataset subset")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of training samples to load")
    parser.add_argument("--num_test", type=int, default=100, help="Number of held-out test samples (scene-level split)")
    parser.add_argument("--manifest", type=str, default="split_manifest.json", help="Path to save train/test split manifest")
    parser.add_argument("--proposed", action="store_true", help="Train proposed GUSLGridDehazePipeline (Green-CSIG)")
    parser.add_argument("--smoke_test", action="store_true", help="Run end-to-end smoke test on synthetic data")
    parser.add_argument("--output_model", type=str, default="gusl_model.pkl", help="Save path for trained pipeline")
    parser.add_argument("--evaluate_only", type=str, default="", help="Path to pre-trained model for evaluation")
    args = parser.parse_args()

    config = GUSLConfig()

    if args.evaluate_only:
        print(f"Loading pre-trained GUSL-Dehaze pipeline from {args.evaluate_only}...")
        pipeline = GUSLDehazePipeline.load(args.evaluate_only)
        test_hazy, test_clear, _ = generate_synthetic_data(num_samples=5)
    elif args.smoke_test or not args.data_dir:
        print("Starting GUSL-Dehaze SMOKE TEST using synthetic paired images...")
        hazy_imgs, clear_imgs, betas = generate_synthetic_data(num_samples=8)
        train_hazy, train_clear = hazy_imgs[:6], clear_imgs[:6]
        train_betas = betas[:6]
        test_hazy, test_clear = hazy_imgs[6:], clear_imgs[6:]

        pipeline = GUSLDehazePipeline(config)
        pipeline.fit(train_hazy, train_clear, gt_betas=train_betas, max_samples_per_scale=5000)
        pipeline.save(args.output_model)
    else:
        print(f"Loading data from {args.data_dir} ({args.subset})...")
        if args.subset == "its":
            train_hazy, train_clear, train_betas, test_hazy, test_clear, _ = load_reside_scene_split(
                args.data_dir,
                train_count=args.num_samples,
                test_count=args.num_test,
                seed=42,
                manifest_path=args.manifest,
            )
        else:
            hazy_imgs, clear_imgs, betas = load_reside_pairs(args.data_dir, subset=args.subset, max_count=args.num_samples)
            split_idx = int(0.85 * len(hazy_imgs))
            train_hazy, train_clear = hazy_imgs[:split_idx], clear_imgs[:split_idx]
            train_betas = betas[:split_idx] if betas else None
            test_hazy, test_clear = hazy_imgs[split_idx:], clear_imgs[split_idx:]

        pipeline_cls = GUSLGridDehazePipeline if args.proposed else GUSLDehazePipeline
        pipeline = pipeline_cls(config)
        pipeline.fit(train_hazy, train_clear, gt_betas=train_betas)
        pipeline.save(args.output_model)

    print("\n=== Evaluating on Test Set ===")
    psnr_scores = []
    ssim_scores = []
    raw_psnr_scores = []

    for i in range(len(test_hazy)):
        hazy = test_hazy[i]
        gt = test_clear[i]
        dehazed = pipeline.dehaze(hazy)

        p = compute_psnr(dehazed, gt)
        s = compute_ssim(dehazed, gt)
        raw_p = compute_psnr(hazy, gt)

        psnr_scores.append(p)
        ssim_scores.append(s)
        raw_psnr_scores.append(raw_p)

        print(f"Sample {i+1}: Hazy PSNR: {raw_p:.2f} dB -> Dehazed PSNR: {p:.2f} dB, SSIM: {s:.4f}")

    print("\n=== Benchmark Summary ===")
    print(f"Mean Input PSNR:   {np.mean(raw_psnr_scores):.2f} dB")
    print(f"Mean Dehazed PSNR: {np.mean(psnr_scores):.2f} dB (+{np.mean(psnr_scores) - np.mean(raw_psnr_scores):.2f} dB gain)")
    print(f"Mean Dehazed SSIM: {np.mean(ssim_scores):.4f}")
    print(f"Pipeline saved to: {args.output_model}")

if __name__ == "__main__":
    main()
