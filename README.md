# GUSL-Dehaze: A Green U-Shaped Learning Approach to Image Dehazing

An implementation of the paper:
> **GUSL-Dehaze: A Green U-Shaped Learning Approach to Image Dehazing**  
> *Mahtab Movaheddrad, Laurence Palmer, C.-C. Jay Kuo (University of Southern California)*  
> arXiv:2510.20266

---

## 🏛 Architecture Overview

GUSL-Dehaze completely avoids deep learning, backpropagation, and heavy GPUs. Instead, it combines a physics-based model with a Green Learning (GL) framework in a feed-forward U-shaped architecture:

```
                            ┌─────────────────────────────────────────┐
                            │               Hazy Image                │
                            └────────────────────┬────────────────────┘
                                                 │
            ┌────────────────────────────────────┴────────────────────────────────────┐
            ▼                                                                         ▼
   [ Module 1: Modified DCP ]                                             [ Module 2: Representation Learning ]
   • Random Forest Omega Regressor                                        • Cascaded Multi-hop PixelHop (Saab Transform)
   • Dark Channel Prior & Airlight (A)                                    • Supervised Relevant Feature Test (RFT)
   • Edge-preserving Guided Filtering                                     • Least-Squares Normal Transform (LNT)
   • Preliminary Scene Radiance J                                         • Level 1 (Raw) & Level 2 (Secondary) Features
            │                                                                         │
            └────────────────────────────────────┬────────────────────────────────────┘
                                                 ▼
                               [ Module 3: Decision Learning ]
                               • Multiscale U-shaped Architecture (32x32 -> 64x64 -> 128x128 -> 256x256)
                               • Dual-perspective XGBoost Regressors per level & channel
                               • Successive residual resampling and integration
                                                 ▼
                                        Dehazed Clean Image
```

---

## 📁 Repository Structure

```
gusl/
├── config.py                 # Hyperparameters (patch sizes, tree depths, thresholds)
├── dcp/
│   ├── __init__.py
│   ├── guided_filter.py      # Fast guided image filtering
│   ├── dcp_model.py          # Classical DCP pipeline (airlight, transmission, radiance)
│   └── omega_regressor.py    # Random Forest predicting adaptive omega
├── representation/
│   ├── __init__.py
│   ├── saab.py               # Saab transform (DC/AC decomposition + PCA)
│   ├── pixelhop.py           # Multi-hop cascaded feature extractor
│   ├── rft.py                # Relevant Feature Test (feature selection)
│   └── lnt.py                # Least-Squares Normal Transform (secondary features)
├── decision/
│   ├── __init__.py
│   └── u_xgboost.py          # Multiscale U-shaped XGBoost residual regressors
├── pipeline.py               # Full end-to-end GUSL-Dehaze pipeline
├── train.py                  # Training script for RESIDE (OTS / ITS) or custom data
└── requirements.txt          # Dependencies
```

---

## ⚙️ Installation

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Quickstart & Verification

### 1. Run Smoke-Test (Synthetic Verification)
Run the self-contained end-to-end test with synthetic hazy/clear pairs generated from the Atmospheric Scattering Model (ASM):

```bash
python train.py --smoke_test --output_model gusl_model.pkl
```

### 2. Training on RESIDE Benchmark (ITS / OTS)
Place RESIDE dataset with paired `hazy/` and `clear/` directories:

```bash
# Indoor Training Set (ITS)
python train.py --data_dir /path/to/RESIDE/ITS --subset its --num_samples 1000 --output_model gusl_its.pkl

# Outdoor Training Set (OTS)
python train.py --data_dir /path/to/RESIDE/OTS --subset ots --num_samples 2000 --output_model gusl_ots.pkl
```

### 3. Evaluate Pretrained Pipeline
```bash
python train.py --evaluate_only gusl_model.pkl
```

### 4. Inference in Python Code
```python
import cv2
from pipeline import GUSLDehazePipeline

# Load trained pipeline
pipeline = GUSLDehazePipeline.load("gusl_model.pkl")

# Read hazy image (RGB, float32 in [0, 1])
hazy_bgr = cv2.imread("hazy_image.png")
hazy_rgb = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB).astype(float) / 255.0

# Dehaze
dehazed_rgb = pipeline.dehaze(hazy_rgb)

# Save result
dehazed_bgr = cv2.cvtColor((dehazed_rgb * 255).astype("uint8"), cv2.COLOR_RGB2BGR)
cv2.imwrite("dehazed_image.png", dehazed_bgr)
```
