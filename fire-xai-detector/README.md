# 🔥 FireXAI — Fire & Smoke Detection with Explainable AI

A professional, production-ready fire and smoke detection system built on YOLOv8, with full Explainable AI (LIME & SHAP) integration, dual-model context awareness, and a React dashboard. Runs on **CPU and GPU** automatically.

---

## Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Module Breakdown](#module-breakdown)
  - [Backend](#backend-modules)
  - [Frontend](#frontend-modules)
- [Data Flow — Step by Step](#data-flow--step-by-step)
- [XAI Explained](#xai-explained)
- [API Reference](#api-reference)
- [Setup & Running](#setup--running)
- [Configuration](#configuration)
- [Adding New Models or Classes](#adding-new-models-or-classes)

---

## Project Overview

FireXAI does two things that standard detection systems don't:

1. **Dual-model detection** — A fire/smoke model detects the hazard. A second context model detects *what is nearby* (vehicles, trees, buildings, wood) to compute how dangerous the situation is.

2. **Explainability** — Instead of just saying "fire detected", the system shows *why* using LIME (which image regions mattered) and SHAP (pixel-level contribution heatmap). This makes the system auditable and trustworthy for real deployments.

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        INPUT                                 │
│              Image / Video Frame / RTSP                      │
└─────────────────────────┬────────────────────────────────────┘
                          │
                    Preprocessor
                 (resize, normalize)
                          │
           ┌──────────────┴──────────────┐
           │                             │
    ┌──────▼──────┐               ┌──────▼──────┐
    │  Model 1    │               │  Model 2    │
    │  YOLOv8     │               │  YOLOv8     │
    │ Fire/Smoke  │               │  Context    │
    │ (your .pt)  │               │ Tree/Car... │
    └──────┬──────┘               └──────┬──────┘
           │                             │
    ┌──────▼──────┐               ┌──────▼──────┐
    │    LIME     │               │    SHAP     │
    │  Explainer  │               │  Explainer  │
    │ (superpixel)│               │ (heatmap)   │
    └──────┬──────┘               └──────┬──────┘
           │                             │
           └──────────────┬──────────────┘
                          │
                  Risk Fusion Engine
              (severity score + reasoning)
                          │
                  FastAPI Backend
            /detect · /explain · /analyze
                          │
                  React Dashboard
         Detection · Risk · XAI tabs
```

---

## Module Breakdown

### Backend Modules

```
backend/
├── main.py
├── config.py
├── .env
├── models/
├── detectors/
│   ├── fire_detector.py
│   └── context_detector.py
├── explainers/
│   ├── lime_explainer.py
│   └── shap_explainer.py
├── fusion/
│   └── risk_engine.py
└── utils/
    ├── model_registry.py
    └── image_utils.py
```

---

#### `main.py` — FastAPI Application Entry Point

The top-level application. Registers all routes, sets up CORS, and manages application lifespan (model loading on startup, cleanup on shutdown).

**Endpoints exposed:**
- `GET  /status` — device info, model load status
- `POST /detect` — run detection only
- `POST /explain/lime` — LIME explanation only
- `POST /explain/shap` — SHAP explanation only
- `POST /analyze` — full pipeline (detect + XAI + risk)

All endpoints accept confidence thresholds as form parameters so the frontend sliders control detection sensitivity per request.

---

#### `config.py` — Settings & Environment

Reads all configuration from `.env` using Pydantic Settings. Provides a `resolved_device` property that automatically picks `cuda` if a GPU is present, otherwise `cpu`.

**Key settings:** model paths, confidence thresholds, LIME sample count, SHAP max evals, upload size limit, API host/port.

---

#### `models/` — Model Storage

Drop your `.pt` YOLOv8 weight files here. The registry loads them by name as configured in `.env`. No code changes needed to swap a model.

---

#### `detectors/fire_detector.py` — Fire & Smoke Detection

Wraps YOLOv8 Model 1. Accepts a confidence threshold per call (from the UI slider). Returns a `DetectionResult` dataclass containing:

- List of `Detection` objects (label, confidence, bounding box coordinates, source model tag)
- Aggregate flags: `has_fire`, `has_smoke`, `max_confidence`
- Inference time in milliseconds

---

#### `detectors/context_detector.py` — Context Object Detection

Wraps YOLOv8 Model 2. Detects environmental objects (tree, vehicle, building, wood, person, etc.) that affect fire risk. Gracefully disabled if no context model is configured.

Contains `CONTEXT_RISK_WEIGHTS` — a dictionary mapping class names to danger scores (0.0–1.0). Add new classes here as your context model's vocabulary grows.

---

#### `explainers/lime_explainer.py` — LIME Explanation

LIME (Local Interpretable Model-agnostic Explanations) works by dividing the image into superpixels, hiding them one by one, and measuring how each removal changes the model's confidence.

**Output:**
- Overlay image with highlighted superpixels (regions that most influenced the prediction)
- Per-region importance scores (positive = pushed confidence up, negative = pushed it down)

**CPU performance tip:** Reduce `LIME_NUM_SAMPLES` in `.env` or use the slider on the UI. 150 samples is a good balance for speed vs accuracy on CPU.

---

#### `explainers/shap_explainer.py` — SHAP Explanation

SHAP (SHapley Additive exPlanations) uses game theory to assign a contribution score to every pixel, answering: *"how much did this pixel contribute to the final confidence score?"*

**Output:**
- Heatmap overlay blended with the original image (red/yellow = high contribution, blue = low)
- Peak contribution value, mean, and number of evaluations used

**Note on zeros:** If SHAP values appear near-zero, it means the model is so confident that even masking regions doesn't change its output much. The system detects this and shows a warm uniform heatmap with an explanation note.

---

#### `fusion/risk_engine.py` — Risk Assessment

Combines outputs from both detectors into a structured `RiskAssessment`. Uses an auditable rule-based system (not a black box).

**Severity levels:** NONE → LOW → MEDIUM → HIGH → CRITICAL

**Rules applied:**
1. Base score from fire/smoke confidence
2. Bonus if both fire and smoke are present simultaneously
3. Bonus for multiple separate fire regions
4. Per-object risk weight contribution from context detections

**Output:** severity level, score (0–1), color code, human-readable reasoning list, recommended actions.

---

#### `utils/model_registry.py` — Model Registry

Singleton that loads and holds all YOLO models. Handles the PyTorch 2.6 `weights_only` compatibility patch automatically. Supports registering additional models at runtime via `registry.register(name, path)`.

---

#### `utils/image_utils.py` — Image Processing & BBox Drawing

Handles all image I/O: reading uploads, base64 encoding for API responses, and drawing bounding boxes.

**BBox drawing uses PIL (not OpenCV)** for high-quality anti-aliased output:
- Rounded label backgrounds
- Semi-transparent box fill
- Font size and line thickness scale with image resolution
- Labels always visible: if a box is near the top edge, the label draws inside the box instead of above it

---

### Frontend Modules

```
frontend/src/
├── main.jsx
├── App.jsx
├── index.css
├── pages/
│   └── Dashboard.jsx
├── store/
│   └── useStore.js
├── utils/
│   ├── api.js
│   └── severity.js
└── components/
    ├── layout/
    │   └── Navbar.jsx
    ├── detection/
    │   ├── UploadZone.jsx
    │   ├── DetectionPanel.jsx
    │   └── RiskPanel.jsx
    └── xai/
        └── XAIPanel.jsx
```

---

#### `pages/Dashboard.jsx` — Main Page

Orchestrates the entire UI. Hosts the left control panel (upload, confidence sliders, XAI toggles, analyze button) and the right result panel (tabbed: Detection / Risk / XAI).

**Confidence sliders:** Fire/Smoke and Context model thresholds are controlled independently and sent with every request — no backend restart needed.

**LIME samples slider:** Visible when LIME is enabled. Lets the user trade speed for accuracy (50 = very fast, 500 = most accurate).

---

#### `store/useStore.js` — Global State (Zustand)

Single source of truth for: selected file, preview URL, analysis result, LIME/SHAP results, loading state, active tab, confidence settings, and error messages.

---

#### `utils/api.js` — API Client

Axios-based client that sends all requests to the FastAPI backend via the Vite proxy (`/api` → `http://localhost:8000`). All confidence and XAI parameters are passed as form fields.

---

#### `components/detection/DetectionPanel.jsx` — Detection Results

Displays the annotated image with bounding boxes, fire/smoke status cards, and a full list of all detections with per-detection confidence bars color-coded by severity.

---

#### `components/detection/RiskPanel.jsx` — Risk Assessment Display

Shows the severity badge, score, analysis reasoning (bullet points from the rule engine), detected context objects (highlighted if high-risk), and recommended actions.

---

#### `components/xai/XAIPanel.jsx` — XAI Visualization

Side-by-side original vs explanation image for both LIME and SHAP. Includes:
- LIME: region importance bar chart (green = positive, red = negative contribution)
- SHAP: color scale legend, peak contribution value, note if heatmap is uniform
- Tooltip explanations for non-technical users

---

## Data Flow — Step by Step

```
1. User uploads image via drag-and-drop or file picker
2. User sets confidence thresholds via sliders (default 59%)
3. User optionally enables LIME and/or SHAP
4. User clicks Analyze

5. Frontend sends POST /analyze with:
   - image file
   - fire_conf, context_conf (from sliders)
   - run_lime, run_shap (from toggles)
   - lime_samples (from LIME slider)

6. Backend:
   a. Reads and validates image
   b. fire_detector.predict(img, conf=fire_conf)
      → runs YOLOv8 Model 1 → returns DetectionResult
   c. context_detector.predict(img, conf=context_conf)
      → runs YOLOv8 Model 2 → returns ContextResult
   d. risk_engine.assess(fire_result, context_result)
      → applies rules → returns RiskAssessment
   e. draw_boxes(img, all_detections)
      → PIL draws crisp bboxes on original image
   f. If run_lime=True and fire detected:
      → lime_explainer.explain(img_rgb)
      → perturbs superpixels → returns overlay + scores
   g. If run_shap=True and fire detected:
      → shap_explainer.explain(img_rgb)
      → computes pixel Shapley values → returns heatmap

7. Backend returns JSON with:
   - fire detections, context detections
   - risk assessment
   - original image (base64)
   - annotated image with bboxes (base64)
   - LIME overlay + segment scores (if requested)
   - SHAP heatmap + stats (if requested)

8. Frontend renders:
   - Detection tab: annotated image + detection list
   - Risk tab: severity badge + reasoning + actions
   - XAI tab: side-by-side original vs explanation
```

---

## XAI Explained

### Why XAI matters

Without explainability, an AI system is a black box. A safety officer has no way to trust or verify a "fire detected" alert. LIME and SHAP make the decision transparent and auditable.

### LIME — Which regions matter?

LIME divides the image into superpixels (coherent image regions), then systematically hides each one and asks the model: *"Do you still detect fire?"* Regions whose removal causes the biggest confidence drop are the most important.

- **Green bar** in the chart = this region increased fire confidence
- **Red bar** = this region suppressed fire confidence (may have been a distractor)
- Use for: real-time operator trust, identifying false-positive causes

### SHAP — How much did each pixel contribute?

SHAP uses coalition game theory (Shapley values) to fairly distribute the model's final confidence score across all pixels. Every pixel gets a score: *"without this pixel, how much would the confidence change?"*

- **Red/yellow pixels** = high contribution to detection
- **Blue pixels** = low or no contribution
- Use for: post-incident forensic analysis, model auditing, reports

---

## API Reference

### `POST /analyze`

Full pipeline in one call.

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | image | required | JPEG/PNG/BMP/WEBP |
| `fire_conf` | float | 0.59 | Fire model confidence threshold |
| `context_conf` | float | 0.59 | Context model confidence threshold |
| `run_lime` | bool | false | Run LIME explanation |
| `run_shap` | bool | false | Run SHAP explanation |
| `lime_samples` | int | 150 | LIME perturbation samples |

### `POST /detect`

Detection only (fast). Same params as `/analyze` minus XAI fields.

### `GET /status`

Returns device (CPU/GPU), CUDA availability, and model load status.

---

## Setup & Running

### Prerequisites

- Python 3.10–3.13
- Node.js 18+

### Backend

```bash
cd fire-xai-detector/backend

# Create virtual environment
python3 -m venv ../venv
source ../venv/bin/activate

# Install PyTorch (pick one)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu   # CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 # GPU

# Install dependencies
pip install -r requirements.txt

# Place your model
cp /path/to/fire_smoke.pt models/fire_smoke.pt

# Start
python3 main.py
# → http://localhost:8000
```

### Frontend

```bash
cd fire-xai-detector/frontend
npm install
npm run dev
# → http://localhost:3000
```

---

## Configuration

All settings in `backend/.env`:

```env
DEVICE=auto                      # auto | cpu | cuda
FIRE_MODEL_PATH=models/fire_smoke.pt
CONTEXT_MODEL_PATH=models/context.pt   # set to "" to disable
FIRE_CONFIDENCE=0.59
CONTEXT_CONFIDENCE=0.59
LIME_NUM_SAMPLES=150
SHAP_MAX_EVALS=500
API_PORT=8000
MAX_UPLOAD_MB=20
```

---

## Adding New Models or Classes

**New detection model:**
1. Drop `.pt` file into `backend/models/`
2. Set path in `.env`
3. Restart backend — done

**New context class:**
Open `backend/detectors/context_detector.py` and add to `CONTEXT_RISK_WEIGHTS`:
```python
"chemical_tank": 1.0,
"haystack":      0.85,
```

No other files need to change.

---

## License

MIT
