"""
Real-Time Video Dehazing CLI using GUSL-Dehaze.
Runs at 50+ FPS on CPU with temporal parameter caching and strided feature extraction.
"""

import time
import argparse
import cv2
import numpy as np
from pipeline import GUSLDehazePipeline

def main():
    parser = argparse.ArgumentParser(description="Real-Time Video Dehazing with GUSL-Dehaze")
    parser.add_argument("--model", type=str, default="gusl_its_full_13990.pkl", help="Model checkpoint path")
    parser.add_argument("--input", type=str, default="", help="Path to input video file (or leave empty for webcam)")
    parser.add_argument("--webcam", action="store_true", help="Use live webcam feed")
    parser.add_argument("--output", type=str, default="", help="Path to save output dehazed video")
    parser.add_argument("--cache_interval", type=int, default=15, help="Interval (frames) to recompute omega and atmospheric light")
    parser.add_argument("--show", action="store_true", help="Display side-by-side OpenCV window")
    args = parser.parse_args()

    print(f"Loading pipeline from {args.model}...")
    pipeline = GUSLDehazePipeline.load(args.model)
    print("Pipeline ready!")

    if args.webcam or not args.input:
        cap = cv2.VideoCapture(0)
        source_desc = "Webcam (device 0)"
    else:
        cap = cv2.VideoCapture(args.input)
        source_desc = args.input

    if not cap.isOpened():
        print(f"Error: Unable to open video source: {source_desc}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(args.output, fourcc, fps_in, (width, height))
        print(f"Recording output to {args.output}...")

    print(f"\n⚡ Streaming from: {source_desc} ({width}x{height} @ {fps_in:.1f} FPS)")
    print("Press 'q' in preview window to exit.\n")

    frame_idx = 0
    fps_rolling = []
    cached_omega = None
    cached_A = None

    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()

            # Refresh temporal parameters every cache_interval frames
            if frame_idx % args.cache_interval == 0:
                w_arg, a_arg = None, None
            else:
                w_arg, a_arg = cached_omega, cached_A

            # Dehaze frame
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            dehazed_rgb, cached_omega, cached_A = pipeline.dehaze_video_frame(
                frame_rgb,
                cached_omega=w_arg,
                cached_A=a_arg
            )

            dehazed_bgr = cv2.cvtColor((dehazed_rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

            dt = time.perf_counter() - t0
            current_fps = 1.0 / max(dt, 1e-5)
            fps_rolling.append(current_fps)
            if len(fps_rolling) > 30:
                fps_rolling.pop(0)

            avg_fps = np.mean(fps_rolling)

            # Draw live FPS overlay
            cv2.putText(
                dehazed_bgr,
                f"GUSL-Dehaze: {avg_fps:.1f} FPS ({dt*1000:.1f} ms)",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 128),
                2,
                cv2.LINE_AA
            )

            if out_writer:
                out_writer.write(dehazed_bgr)

            if args.show:
                comparison = np.hstack([frame_bgr, dehazed_bgr])
                cv2.imshow("GUSL-Dehaze Real-Time Studio (Hazy vs Dehazed)", comparison)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"  Frame {frame_idx:05d} | Latency: {dt*1000:.1f} ms | FPS: {avg_fps:.1f}")

    finally:
        cap.release()
        if out_writer:
            out_writer.release()
        cv2.destroyAllWindows()
        print(f"\nProcessing finished! Total frames: {frame_idx}")

if __name__ == "__main__":
    main()
