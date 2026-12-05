import os
import io
import time
import base64
import glob
from typing import Dict, Any, Optional

from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import cv2
from PIL import Image

from pipeline import GUSLDehazePipeline
from config import GUSLConfig

app = Flask(__name__)

# Global model cache
MODELS: Dict[str, GUSLDehazePipeline] = {}
CURRENT_MODEL_NAME = "gusl_its_full_13990.pkl"

DEFAULT_MODELS = [
    "gusl_its_full_13990.pkl",
    "gusl_its_t4_1500.pkl",
    "gusl_sots_outdoor.pkl",
    "gusl_its_t4_sharp.pkl"
]

def get_available_models():
    models = sorted(glob.glob("*.pkl"))
    return [m for m in models if os.path.exists(m)]

def load_model(model_name: str) -> Optional[GUSLDehazePipeline]:
    global CURRENT_MODEL_NAME
    if model_name in MODELS:
        CURRENT_MODEL_NAME = model_name
        return MODELS[model_name]

    if not os.path.exists(model_name):
        return None

    try:
        print(f"Loading GUSL pipeline from {model_name}...")
        pipeline = GUSLDehazePipeline.load(model_name)
        MODELS[model_name] = pipeline
        CURRENT_MODEL_NAME = model_name
        print(f"Successfully loaded {model_name}!")
        return pipeline
    except Exception as e:
        print(f"Error loading {model_name}: {e}")
        return None

# Initial model preload
avail = get_available_models()
if "gusl_its_full_13990.pkl" in avail:
    load_model("gusl_its_full_13990.pkl")
elif avail:
    load_model(avail[0])

def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))

def compute_ssim_channel(img1: np.ndarray, img2: np.ndarray) -> float:
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12)
    return float(np.mean(ssim_map))

def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    scores = [compute_ssim_channel(img1[:, :, c], img2[:, :, c]) for c in range(3)]
    return float(np.mean(scores))

def array_to_base64(img_arr: np.ndarray) -> str:
    """Convert float32 [0, 1] or uint8 array (RGB or grayscale) to base64 PNG data URL."""
    if img_arr.dtype != np.uint8:
        img_arr = (np.clip(img_arr, 0.0, 1.0) * 255).astype(np.uint8)

    if img_arr.ndim == 2:
        pil_img = Image.fromarray(img_arr, mode='L')
    else:
        pil_img = Image.fromarray(img_arr, mode='RGB')

    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{encoded}"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/models", methods=["GET"])
def api_models():
    models = get_available_models()
    return jsonify({
        "models": models,
        "current_model": CURRENT_MODEL_NAME
    })

@app.route("/api/select_model", methods=["POST"])
def api_select_model():
    data = request.get_json() or {}
    model_name = data.get("model_name")
    if not model_name or not os.path.exists(model_name):
        return jsonify({"success": False, "error": "Model not found"}), 404

    loaded = load_model(model_name)
    if loaded is None:
        return jsonify({"success": False, "error": "Failed to load model"}), 500

    return jsonify({"success": True, "current_model": CURRENT_MODEL_NAME})

@app.route("/api/samples", methods=["GET"])
def api_samples():
    samples_dir = os.path.join(app.static_folder or "static", "samples")
    if not os.path.exists(samples_dir):
        return jsonify([])

    hazy_files = sorted(glob.glob(os.path.join(samples_dir, "*_hazy.*")))
    sample_list = []
    for h in hazy_files:
        base = os.path.basename(h)
        name_key = base.replace("_hazy.jpg", "").replace("_hazy.png", "")
        # Look for matching clear
        clear_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            cand = os.path.join(samples_dir, f"{name_key}_clear{ext}")
            if os.path.exists(cand):
                clear_path = f"/static/samples/{os.path.basename(cand)}"
                break

        title = name_key.replace("_", " ").title()
        sample_list.append({
            "id": name_key,
            "title": title,
            "hazy_url": f"/static/samples/{base}",
            "clear_url": clear_path
        })
    return jsonify(sample_list)

@app.route("/api/dehaze", methods=["POST"])
def api_dehaze():
    pipeline = load_model(CURRENT_MODEL_NAME)
    if pipeline is None:
        return jsonify({"error": "No model loaded"}), 500

    hazy_img = None
    clear_img = None

    # Check for direct file upload
    if "hazy_file" in request.files:
        h_file = request.files["hazy_file"]
        h_bytes = h_file.read()
        nparr = np.frombuffer(h_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is not None:
            hazy_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Or preset sample path
    elif request.form.get("sample_url"):
        sample_rel = request.form.get("sample_url").lstrip("/")
        if os.path.exists(sample_rel):
            bgr = cv2.imread(sample_rel)
            if bgr is not None:
                hazy_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if hazy_img is None:
        return jsonify({"error": "Failed to read hazy image"}), 400

    # Optional ground truth clear image
    if "clear_file" in request.files:
        c_file = request.files["clear_file"]
        c_bytes = c_file.read()
        nparr = np.frombuffer(c_bytes, np.uint8)
        bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr is not None:
            clear_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    elif request.form.get("clear_url"):
        c_rel = request.form.get("clear_url").lstrip("/")
        if os.path.exists(c_rel):
            bgr = cv2.imread(c_rel)
            if bgr is not None:
                clear_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Ensure canonical resolution for evaluation (or original resolution)
    orig_h, orig_w = hazy_img.shape[:2]
    # Resize to canonical 256x256 for rapid model evaluation
    hazy_proc = cv2.resize(hazy_img, (256, 256), interpolation=cv2.INTER_LINEAR)
    if clear_img is not None:
        clear_proc = cv2.resize(clear_img, (256, 256), interpolation=cv2.INTER_LINEAR)
    else:
        clear_proc = None

    start_t = time.time()

    # Step 1: Adaptive Omega
    omega_val = float(pipeline.omega_regressor.predict(hazy_proc))

    # Step 2: Preliminary DCP Dehazing & physics maps
    dark_map = pipeline.dcp_model.compute_dark_channel(hazy_proc)
    A_light = pipeline.dcp_model.estimate_atmospheric_light(hazy_proc, dark_map)
    t_raw = pipeline.dcp_model.estimate_transmission(hazy_proc, A_light, omega=omega_val)
    t_refined = pipeline.dcp_model.refine_transmission(hazy_proc, t_raw)
    J_dcp = pipeline.dcp_model.recover_radiance(hazy_proc, A_light, t_refined)

    # Step 3: Full pipeline multiscale U-XGBoost dehazing
    dehazed_256 = pipeline.dehaze(hazy_proc)

    # Upscale dehazed output back to original size if desired
    if (orig_h, orig_w) != (256, 256):
        dehazed_orig = cv2.resize(dehazed_256, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    else:
        dehazed_orig = dehazed_256

    latency_ms = (time.time() - start_t) * 1000.0

    # Calculate metrics if clear image provided
    metrics = None
    if clear_proc is not None:
        raw_psnr = compute_psnr(hazy_proc, clear_proc)
        raw_ssim = compute_ssim(hazy_proc, clear_proc)
        dehazed_psnr = compute_psnr(dehazed_256, clear_proc)
        dehazed_ssim = compute_ssim(dehazed_256, clear_proc)
        mse = float(np.mean((dehazed_256 - clear_proc) ** 2))
        metrics = {
            "hazy_psnr": round(raw_psnr, 2),
            "hazy_ssim": round(raw_ssim, 4),
            "dehazed_psnr": round(dehazed_psnr, 2),
            "dehazed_ssim": round(dehazed_ssim, 4),
            "psnr_gain": round(dehazed_psnr - raw_psnr, 2),
            "ssim_gain": round(dehazed_ssim - raw_ssim, 4),
            "mse": round(mse, 5)
        }

    return jsonify({
        "success": True,
        "model_used": CURRENT_MODEL_NAME,
        "latency_ms": round(latency_ms, 1),
        "parameters": {
            "omega": round(omega_val, 4),
            "atmospheric_light": [round(float(v), 3) for v in A_light]
        },
        "metrics": metrics,
        "images": {
            "hazy": array_to_base64(hazy_img),
            "dehazed": array_to_base64(dehazed_orig),
            "dark_channel": array_to_base64(dark_map),
            "transmission": array_to_base64(t_refined),
            "preliminary_dcp": array_to_base64(J_dcp),
            "clear": array_to_base64(clear_img) if clear_img is not None else None
        }
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5005))
    print(f"\n=======================================================")
    print(f"🌿 GUSL-Dehaze Web Application Running on http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    app.run(host="0.0.0.0", port=port, debug=False)
