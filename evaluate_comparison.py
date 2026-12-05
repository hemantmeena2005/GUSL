"""
Comparative Benchmark Script: Baseline GUSL-Dehaze vs Proposed GUSL-GridDehaze
Quantifies:
  1. Reconstruction Quality: PSNR (dB), SSIM, MSE
  2. Computational Efficiency: Latency (ms), Throughput (FPS)
  3. Model Complexity: Checkpoint File Size (MB)
  4. Visual Quality Analysis: Side-by-side qualitative comparisons
"""

import os
import csv
import json
import time
import argparse
from typing import List, Tuple, Dict
import numpy as np
import cv2
from PIL import Image

from pipeline import GUSLDehazePipeline
from pipeline_proposed import GUSLGridDehazePipeline
from train import compute_psnr, compute_ssim, load_reside_pairs

def run_benchmark(
    baseline_path: str,
    proposed_path: str,
    test_hazy: List[np.ndarray],
    test_clear: List[np.ndarray],
    output_prefix: str = "eval"
) -> Dict[str, Dict[str, float]]:
    print(f"\n=======================================================")
    print(f"📊 Running Comparative Benchmark on {len(test_hazy)} Test Pairs")
    print(f"=======================================================\n")

    print(f"Loading Baseline Model: {baseline_path}...")
    baseline_model = GUSLDehazePipeline.load(baseline_path)
    base_size_mb = os.path.getsize(baseline_path) / (1024 * 1024)

    print(f"Loading Proposed Model: {proposed_path}...")
    proposed_model = GUSLGridDehazePipeline.load(proposed_path)
    prop_size_mb = os.path.getsize(proposed_path) / (1024 * 1024)

    # Metrics storage
    raw_psnr, raw_ssim, raw_mse = [], [], []
    base_psnr, base_ssim, base_mse, base_latency = [], [], [], []
    prop_psnr, prop_ssim, prop_mse, prop_latency = [], [], [], []
    per_image_rows = []

    # Warmup
    _ = baseline_model.dehaze(test_hazy[0])
    _ = proposed_model.dehaze(test_hazy[0])

    for i in range(len(test_hazy)):
        h = test_hazy[i]
        c = test_clear[i]
        if h.dtype == np.uint8: h = h.astype(np.float32) / 255.0
        if c.dtype == np.uint8: c = c.astype(np.float32) / 255.0

        raw_p = compute_psnr(h, c)
        raw_s = compute_ssim(h, c)
        raw_m = float(np.mean((h.astype(np.float64) - c.astype(np.float64)) ** 2))
        raw_psnr.append(raw_p)
        raw_ssim.append(raw_s)
        raw_mse.append(raw_m)

        # Baseline inference
        t0 = time.perf_counter()
        d_base = baseline_model.dehaze(h)
        base_dt = (time.perf_counter() - t0) * 1000.0
        base_p = compute_psnr(d_base, c)
        base_s = compute_ssim(d_base, c)
        base_m = float(np.mean((d_base.astype(np.float64) - c.astype(np.float64)) ** 2))
        base_psnr.append(base_p)
        base_ssim.append(base_s)
        base_mse.append(base_m)
        base_latency.append(base_dt)

        # Proposed inference
        t0 = time.perf_counter()
        d_prop = proposed_model.dehaze(h)
        prop_dt = (time.perf_counter() - t0) * 1000.0
        prop_p = compute_psnr(d_prop, c)
        prop_s = compute_ssim(d_prop, c)
        prop_m = float(np.mean((d_prop.astype(np.float64) - c.astype(np.float64)) ** 2))
        prop_psnr.append(prop_p)
        prop_ssim.append(prop_s)
        prop_mse.append(prop_m)
        prop_latency.append(prop_dt)

        per_image_rows.append({
            "sample_idx": i,
            "raw_psnr": raw_p, "raw_ssim": raw_s, "raw_mse": raw_m,
            "base_psnr": base_p, "base_ssim": base_s, "base_mse": base_m, "base_latency_ms": base_dt,
            "prop_psnr": prop_p, "prop_ssim": prop_s, "prop_mse": prop_m, "prop_latency_ms": prop_dt,
        })

        if (i + 1) % 10 == 0 or i == len(test_hazy) - 1:
            print(f"Sample [{i+1:03d}/{len(test_hazy):03d}] | Base PSNR: {base_p:.2f} dB -> Prop PSNR: {prop_p:.2f} dB ({prop_p - base_p:+.2f} dB)")

        # Save visual comparison for first 3 samples
        if i < 3:
            h_bgr = cv2.cvtColor((cv2.resize(h, (256, 256)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            b_bgr = cv2.cvtColor((cv2.resize(d_base, (256, 256)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            p_bgr = cv2.cvtColor((cv2.resize(d_prop, (256, 256)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            c_bgr = cv2.cvtColor((cv2.resize(c, (256, 256)) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

            cv2.putText(h_bgr, "Hazy Input", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(b_bgr, "GUSL Baseline", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            cv2.putText(p_bgr, "Ours (Green-CSIG)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2)
            cv2.putText(c_bgr, "Ground Truth", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            comp = np.hstack([h_bgr, b_bgr, p_bgr, c_bgr])
            comp_path = f"{output_prefix}_comparison_sample_{i+1}.png"
            cv2.imwrite(comp_path, comp)
            print(f"  [Saved 4-way visual comparison to {comp_path}]")

    # Aggregate Statistics
    results = {
        "raw": {
            "psnr": float(np.mean(raw_psnr)),
            "ssim": float(np.mean(raw_ssim))
        },
        "baseline": {
            "psnr": float(np.mean(base_psnr)),
            "psnr_std": float(np.std(base_psnr)),
            "ssim": float(np.mean(base_ssim)),
            "ssim_std": float(np.std(base_ssim)),
            "latency_ms": float(np.mean(base_latency)),
            "fps": float(1000.0 / np.mean(base_latency)),
            "size_mb": base_size_mb
        },
        "proposed": {
            "psnr": float(np.mean(prop_psnr)),
            "psnr_std": float(np.std(prop_psnr)),
            "ssim": float(np.mean(prop_ssim)),
            "ssim_std": float(np.std(prop_ssim)),
            "latency_ms": float(np.mean(prop_latency)),
            "fps": float(1000.0 / np.mean(prop_latency)),
            "size_mb": prop_size_mb
        }
    }

    # Print Formatted Thesis Table
    b = results["baseline"]
    p = results["proposed"]
    delta_psnr = p["psnr"] - b["psnr"]
    delta_ssim = p["ssim"] - b["ssim"]

    print("\n" + "="*70)
    print("🎓 MTP THESIS COMPARATIVE RESULTS")
    print("="*70)
    print(f"{'Metric':<25} | {'Baseline (GUSL)':<18} | {'Proposed (Green-CSIG)':<20} | {'Gain (Δ)':<10}")
    print("-" * 78)
    print(f"{'Mean PSNR (dB)':<25} | {b['psnr']:<6.2f} ± {b['psnr_std']:<8.2f} | {p['psnr']:<6.2f} ± {p['psnr_std']:<8.2f} | {delta_psnr:+6.2f} dB")
    print(f"{'Mean SSIM':<25} | {b['ssim']:<6.4f} ± {b['ssim_std']:<8.4f} | {p['ssim']:<6.4f} ± {p['ssim_std']:<8.4f} | {delta_ssim:+6.4f}")
    print(f"{'Inference Latency (ms)':<25} | {b['latency_ms']:<18.2f} | {p['latency_ms']:<20.2f} | {p['latency_ms'] - b['latency_ms']:+6.2f} ms")
    print(f"{'Throughput (FPS on CPU)':<25} | {b['fps']:<18.1f} | {p['fps']:<20.1f} | {p['fps'] - b['fps']:+6.1f} FPS")
    print(f"{'Model File Size (MB)':<25} | {b['size_mb']:<18.2f} | {p['size_mb']:<20.2f} | {p['size_mb'] - b['size_mb']:+6.2f} MB")
    print("="*70 + "\n")

    csv_path = f"{output_prefix}_per_image_metrics.csv"
    if per_image_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_image_rows)
        print(f"Saved per-image metrics to {csv_path}")

    json_path = f"{output_prefix}_summary.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved aggregate metrics to {json_path}")

    return results

def main():
    parser = argparse.ArgumentParser(description="Evaluate Baseline vs Proposed Model")
    parser.add_argument("--baseline", type=str, default="gusl_its_t4_1500.pkl")
    parser.add_argument("--proposed", type=str, default="gusl_grid_proposed_1500.pkl")
    parser.add_argument("--data_dir", type=str, default="its")
    parser.add_argument("--num_test", type=int, default=100)
    parser.add_argument("--manifest", type=str, default="split_manifest.json", help="Path to scene-level split manifest")
    parser.add_argument("--prefix", type=str, default="eval")
    args = parser.parse_args()

    if args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r") as f:
            manifest = json.load(f)
        test_records = manifest.get("test", [])[:args.num_test]
        base_dir = args.data_dir if os.path.exists(args.data_dir) else manifest.get("data_dir", args.data_dir)
        test_hazy, test_clear = [], []
        for rec in test_records:
            h_img = cv2.imread(os.path.join(base_dir, rec["hazy"]))
            c_img = cv2.imread(os.path.join(base_dir, rec["clear"]))
            if h_img is not None and c_img is not None:
                test_hazy.append(cv2.cvtColor(h_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
                test_clear.append(cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        print(f"Loaded {len(test_hazy)} held-out test pairs from manifest: {args.manifest}")
    else:
        hazy_imgs, clear_imgs, _ = load_reside_pairs(args.data_dir, max_count=1500)
        # Use held-out test split (last num_test images)
        test_hazy = hazy_imgs[-args.num_test:]
        test_clear = clear_imgs[-args.num_test:]

    run_benchmark(
        baseline_path=args.baseline,
        proposed_path=args.proposed,
        test_hazy=test_hazy,
        test_clear=test_clear,
        output_prefix=args.prefix
    )

if __name__ == "__main__":
    main()
