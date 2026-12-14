# FireXAI — Explainable Fire & Smoke Detection with Multi-Model Ensemble Consensus and Rule-Based Risk Fusion

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26%20%7C%20v11%20%7C%20v10%20%7C%20v8-0052FF)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Electron](https://img.shields.io/badge/Electron-31%20Desktop-47848F?logo=electron&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**FireXAI** is an end-to-end, auditable, and explainable fire and smoke detection system built to solve the two core operational barriers in safety-critical visual monitoring: **false alarms from colour-driven single-cue confounders** and **black-box opacity**.

Instead of trusting a single neural detector's uncalibrated confidence score, FireXAI combines a **zero-leakage custom YOLO26s detector**, a **heterogeneous 4-voter YOLO ensemble** with an **agreement-dependent confidence floor**, a **three-stage cost-ordered suppression pipeline**, a **bounded six-rule Risk Fusion Engine**, and **opt-in LIME + parallel Partition SHAP visual explanations**, delivered in both a **React web dashboard** and an **offline Electron desktop app** with automatic CUDA-to-CPU fallback.

---

## System Architecture

![FireXAI End-to-End Architecture](docs/images/architecture.png)

### Core Pipeline Order
1. **Stage 1 — Pre-Inference Colour Guard (`~4.8 ms`):** Rejects degenerate uniform/solid-colour inputs using four conservative visual checks (grayscale texture std, Shannon entropy, quadrant spatial variance, hue diversity) with **0% over-blocking** on natural scenes.
2. **Stage 2 — Cross-Model Consensus Voting (`0.02 ms`):** Greedy IoU (`>= 0.20`) clustering across distinct models (max 1 vote per model per cluster) with an agreement-dependent confidence floor:
   - **UNANIMOUS** (`>= 80%` agreement): floor `0.25`, boost `x1.35` (cap `0.98`)
   - **MAJORITY** (`60%–79%` agreement): floor `0.55`, boost `x1.20` (cap `0.98`)
   - **MINIMUM** (`>= 2` voters, `< 60%`): floor `0.72`, boost `x1.00`
   - **SINGLE MODEL** (`1` voter): floor `1.01` — **always suppressed**
   - Explicitly separates **Consensus Tier** from **Boosted Confidence** in both API responses and UI.
3. **Stage 3 — Post-Vote Context Veto:** Uses a non-voting 80-class COCO `YOLO26x` detector to suppress putative fire boxes overlapping 15 known chromatic false-trigger classes (`orange`, `banana`, `pizza`, `traffic light`, `stop sign`, `fire hydrant`, etc.) at `IoU >= 0.15`.
4. **Bounded Six-Rule Risk Fusion (`NONE -> LOW -> MEDIUM -> HIGH -> CRITICAL`):** Combines verdict base, cross-confirmation, joint fire+smoke co-occurrence, confidence top-up, **capped context proximity (`R5 <= 0.24`)**, and **capped multi-seat spread (`R6 <= 0.12`)** with a sentence-level audit trace.
5. **Opt-In Visual Explainability (XAI):** Runs **LIME** superpixel attribution and parallel **Partition SHAP** (separate fire & smoke heatmaps) strictly on surviving non-vetoed detections.

---

## Key Empirical Results

### 1. Zero-Leakage Dataset Hygiene & Custom YOLO26s Training (D-Fire)
Using [`code and dataset/audit_dataset.py`](code%20and%20dataset/audit_dataset.py), we audited all **21,527** D-Fire images with exact SHA-256 and symmetric 64-bit perceptual/horizontal-flip dHash (`Hamming <= 6`), removing `22` blacklisted annotations, `9,831` background-only frames, and **`3,275` cross-split near-duplicate frames leaking between train and test**, yielding **0 / 0 / 0 verified overlaps** across `4,364` train / `1,090` val / `1,659` held-out test images.

Training **YOLO26s** from scratch with **Adam (`lr0 = 0.001`, cosine LR, 100 epochs on RTX 4080)** and fire/smoke-preserving augmentations achieved (best validation checkpoint Epoch 82 evaluated once on the held-out zero-leakage test split):

| Partition / Class | Images | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Speed (RTX 4080) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (Epoch 82) | 1,090 | 0.7679 | 0.7061 | 0.7559 | 0.4213 | — |
| **Held-Out Test (All)** | **1,659** | **0.7393** | **0.6978** | **0.7331** | **0.4052** | **2.28 ms/img** |
| Held-Out Test — Smoke | 1,535 | 0.7950 | 0.7570 | 0.7939 | 0.4850 | — |
| Held-Out Test — Fire | 859 | 0.6840 | 0.6390 | 0.6723 | 0.3250 | — |

![Data Leakage Audit Funnel](docs/images/data_pipeline.png)
![YOLO26s Training Convergence](docs/images/training_results.png)

---

### 2. Controlled Ensemble & Floor-Rule Ablation (`N = 1,659` Zero-Leakage Test Images)
Evaluated via [`benchmark_ensemble.py`](fire-xai-detector/backend/benchmarks/benchmark_ensemble.py) (`conf >= 0.30`, `IoU >= 0.50`):

| Strategy | Precision | Recall | F1 | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slot 1: YOLOv8n (`fire_smoke.pt`) | 0.2862 | 0.1165 | 0.1656 | 480 | 1,197 | 3,640 |
| Slot 3: YOLOv10n (`fire_smoke_v10.pt`) | 0.5338 | 0.3447 | 0.4189 | 1,420 | 1,240 | 2,700 |
| Slot 4: YOLO11x (`firedetect-11x.pt`) | 0.6888 | 0.4728 | 0.5607 | 1,948 | 880 | 2,172 |
| **Slot 5: Custom YOLO26s v2 (Ours)** | **0.7440** | **0.6876** | **0.7147** | **2,833** | 975 | 1,287 |
| Ensemble: Naive Union (1+ voters) | 0.5214 | 0.6922 | 0.5948 | 2,852 | 2,618 | 1,268 |
| Ensemble: Flat Majority (`>= 2`) | 0.6972 | 0.5153 | 0.5926 | 2,123 | 922 | 1,997 |
| **Ensemble: Agreement Floor (Ours)** | **0.8246** | 0.3138 | 0.4546 | 1,293 | **275** | 2,827 |
| **Full Pipeline (Guard + Floor + Veto)** | **0.8246** | 0.3126 | 0.4534 | 1,288 | **274** | 2,832 |

- Cuts false positives by **89.5%** vs. naive union (`2,618 -> 275`), **70.2%** vs. flat majority (`922 -> 275`), and **71.8%** vs. single-model detection (`975 -> 275`).

![Ensemble and Floor-Rule Ablation](docs/images/ensemble_ablation.png)

---

### 3. Real Hard-Negative Suppression (`N = 2,005` Real D-Fire Negatives + Synthetic)
Evaluated via [`benchmark_suppression.py`](fire-xai-detector/backend/benchmarks/benchmark_suppression.py):
- **Real D-Fire test negatives (`2,005` images):** Raw trigger rate **`59.10%`** (`1,185/2,005`) reduced to **`8.33%`** (`167/2,005`) — an **85.9% false-alarm reduction** (Stage 2 suppressed `1,015`, Stage 3 vetoed `3`, Stage 1 had `0%` natural-scene over-blocking).
- **Synthetic solid-colour blocks (`5` images):** **100% blocked** by Stage 1 Colour Guard in `< 5 ms`.

![Per-Stage False-Alarm Suppression Funnel](docs/images/suppression_funnel.png)

---

### 4. Quantitative XAI Faithfulness & Hardware-Normalised Latency
- **XAI Faithfulness ([`benchmark_xai_faithfulness.py`](fire-xai-detector/backend/benchmarks/benchmark_xai_faithfulness.py)):** Partition SHAP achieved **Insertion AUC = `0.7274`** (`+0.1016` over Random `0.6258`) and **Deletion AUC = `0.5952`** (best; lower is better), outperforming low-sample LIME (`0.6393` / `0.6387`).
- **Latency ([`benchmark_latency.py`](fire-xai-detector/backend/benchmarks/benchmark_latency.py)):** **68.66 ms (`14.56 FPS`)** end-to-end across all 5 models on an NVIDIA RTX 4080 Laptop GPU vs. **1,239.96 ms (`0.81 FPS`)** on a 16-core Intel CPU (**18.1x speedup**), with consensus + veto + risk taking only **0.02 ms**.

![XAI Deletion and Insertion Faithfulness](docs/images/xai_faithfulness.png)
![CPU vs RTX 4080 Latency Comparison](docs/images/latency_comparison.png)

---

## Six-Slot Model Registry

| Slot | `.env` Key | Checkpoint | Architecture | Params | Role & Weight |
| --- | --- | --- | --- | ---: | --- |
| Slot 1 | `FIRE_MODEL_PATH` | `fire_smoke.pt` | YOLOv8n | 3.01 M | Active Voter (`w = 1.0`) |
| Slot 2 | `CONTEXT_MODEL_PATH` | `yolo26x.pt` | YOLO26x (COCO 80) | 58.99 M | Context / Veto / Risk |
| Slot 3 | `FIRE_ONLY_MODEL_PATH` | `fire_smoke_v10.pt` | YOLOv10n | 2.71 M | Active Voter (`w = 1.1`) |
| Slot 4 | `SMOKE_ONLY_MODEL_PATH` | `firedetect-11x.pt` | YOLO11x | 56.88 M | Active Voter (`w = 1.1`) |
| Slot 5 | `EXTRA_MODEL_1_PATH` | `SaadFireSmokeCustom.pt` | YOLO26s (Custom v2) | 9.95 M | Active Voter (`w = 1.0`) |
| Slot 6 | `EXTRA_MODEL_2_PATH` | *(unassigned)* | — | — | Reserve Slot |

> **Note on Model Weights:** `.pt` weights exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. Place your checkpoints in `fire-xai-detector/backend/models/` (or train `SaadFireSmokeCustom.pt` from scratch using `code and dataset/train_firexai_v2.py`). Missing optional slots fail gracefully.

---

## Repository Structure

```text
FireXAI/
├── fire-xai-detector/
│   ├── backend/
│   │   ├── main.py                  # FastAPI REST server (/status, /detect, /analyze, /explain/*)
│   │   ├── config.py & .env.example # 6-slot registry & threshold configuration
│   │   ├── detectors/               # FireSmokeDetector, ContextDetector, EnsembleDetector
│   │   ├── ensemble/                # color_guard.py, iou.py, vote.py, context_veto.py
│   │   ├── fusion/risk_engine.py    # Auditable 6-rule Risk Fusion Engine (R5 <= 0.24)
│   │   ├── explainers/              # LIME & parallel Partition SHAP explainers
│   │   ├── utils/                   # ModelRegistry, diagnostics, PIL annotation
│   │   └── benchmarks/              # W2, W10, W11, W14 evaluation scripts & CSV results
│   └── frontend/                    # React 18 + Vite + Tailwind CSS + Zustand dashboard
├── desktop-app/                     # Cross-platform Electron 31 offline wrapper
├── code and dataset/
│   ├── audit_dataset.py             # Zero-leakage SHA-256 + perceptual/flip dHash + bg filter
│   ├── train_firexai_v2.py          # From-scratch Adam YOLO26s training & test eval script
│   └── firexai_v2_from_scratch.ipynb# Ready-to-run Kaggle / Colab GPU notebook
└── docs/images/                     # High-resolution architecture & benchmark figures
```

---

## Quick Start

### Prerequisites
- **Python 3.10–3.12** (NVIDIA CUDA GPU recommended; automatic CPU fallback included)
- **Node.js 18+** & `npm`

### 1. Backend Setup
```bash
cd fire-xai-detector/backend
python -m venv venv

# Activate (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# Activate (Linux / macOS)
# source venv/bin/activate

# Install PyTorch (CUDA 12.8 example — or use CPU wheel if no GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install backend dependencies
pip install -r requirements.txt

# Configure environment & place .pt weights into models/
cp .env.example .env

# Run FastAPI server
python main.py
```
API runs at `http://localhost:8000` (interactive docs: `http://localhost:8000/docs`, health: `http://localhost:8000/status`).

### 2. Frontend Web Dashboard
```bash
cd fire-xai-detector/frontend
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.

### 3. Desktop Application (Electron)
```bash
cd fire-xai-detector/frontend && npm run build
cd ../../desktop-app && npm install && npm start
```
*(On Windows you can also double-click `desktop-app/launch.bat`.)*

---

## Reproducing Training & Benchmarks

```bash
# 1. Audit D-Fire for zero leakage & remove background-only frames
python "code and dataset/audit_dataset.py" --raw-dir /path/to/D-Fire --out-dir ./clean_dfire

# 2. Train custom YOLO26s from scratch with Adam (lr0=0.001) & evaluate on held-out test set
python "code and dataset/train_firexai_v2.py" --raw-dir /path/to/D-Fire --work-dir ./exp_v2 --optimizer Adam --lr0 0.001 --epochs 100

# 3. Run evaluation benchmarks (from fire-xai-detector/backend/)
python benchmarks/benchmark_ensemble.py --images-dir <test/images> --labels-dir <test/labels>
python benchmarks/benchmark_suppression.py --negatives-dir <negatives_dir> --include-synthetic
python benchmarks/benchmark_xai_faithfulness.py --images-dir <test/images> --max-images 10
python benchmarks/benchmark_latency.py --runs 10 --warmup 2
```

---

## API Endpoints

| Endpoint | Method | Description |
| --- | --- | --- |
| `/status` | `GET` | Server health, CUDA/CPU status, and 6-slot model load summary |
| `/diagnostics` | `GET` | Loaded class vocabularies per model slot |
| `/detect` | `POST` | Colour Guard + Ensemble Consensus + Context Veto + Risk Fusion + Annotated Image |
| `/analyze` | `POST` | Full pipeline including opt-in LIME and parallel Partition SHAP explanations |
| `/explain/lime` | `POST` | Standalone LIME superpixel region importance overlay |
| `/explain/shap` | `POST` | Standalone parallel Fire & Smoke Partition SHAP heatmaps |

---

## License

This project is released under the [MIT License](LICENSE).
