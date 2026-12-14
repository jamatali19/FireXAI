"""
FireXAI — FastAPI Backend v2
"""
import sys, os, asyncio
sys.path.insert(0, os.path.dirname(__file__))

from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse as StarletteJSON

from config import settings
from detectors.ensemble_detector import EnsembleDetector
from explainers.lime_explainer import LIMEExplainer
from explainers.shap_explainer import SHAPExplainer
from fusion.risk_engine import RiskFusionEngine
from utils.model_registry import registry
from utils.model_diagnostics import print_model_classes, get_all_model_classes
from ensemble.context_veto import apply_context_veto
from ensemble.color_guard import analyze_image as color_guard_analyze
from utils.image_utils import (
    read_image_bytes, bgr_to_rgb,
    encode_raw_base64, encode_pil_base64, draw_boxes_pil,
)

ensemble_detector: Optional[EnsembleDetector] = None
lime_explainer:    Optional[LIMEExplainer]    = None
shap_explainer:    Optional[SHAPExplainer]    = None
risk_engine = RiskFusionEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ensemble_detector, lime_explainer, shap_explainer
    logger.info("Starting FireXAI backend...")
    registry.load_all()
    print_model_classes(registry)
    ensemble_detector = EnsembleDetector(registry)
    lime_explainer    = LIMEExplainer(registry.combined_model)
    shap_explainer    = SHAPExplainer(registry.combined_model)
    logger.success(
        f"Pipeline ready — voters: {registry.active_ensemble_count} | "
        f"context: {registry.context_model is not None} | "
        f"device: {registry.device.upper()}"
    )
    yield


app = FastAPI(title="FireXAI Detection API", version="2.0.0", lifespan=lifespan)


class TimeoutMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        try:
            return await asyncio.wait_for(call_next(request), timeout=600.0)
        except asyncio.TimeoutError:
            return StarletteJSON({"error": "Request timed out after 600s."}, status_code=504)

app.add_middleware(TimeoutMiddleware)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


def _validate(file: UploadFile):
    if file.content_type not in {"image/jpeg","image/png","image/bmp","image/webp"}:
        raise HTTPException(400, f"Unsupported type: {file.content_type}")

async def _read(file: UploadFile):
    data = await file.read()
    if len(data) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {settings.MAX_UPLOAD_MB} MB)")
    return read_image_bytes(data)

def _parse_bool(val: str) -> bool:
    return str(val).lower() in ("1", "true", "yes")

def _build_boxes(ensemble_result, context_result) -> list[dict]:
    boxes = []
    for d in ensemble_result.detections:
        boxes.append({"label": d.label, "confidence": d.confidence,
                      "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "source": "ensemble"})
    for d in context_result.detections:
        boxes.append(d.to_dict())
    return boxes

def _empty_response(raw_bytes, mime, reasons):
    """Return a clean empty response when color guard or veto fires."""
    return {
        "ensemble": {"verdict": "NONE", "consensus_tier": "NONE", "detections": [], "suppressed_count": 1,
                     "has_fire": False, "has_smoke": False, "cross_confirmed": False,
                     "models_active": 0, "models_fired": 0, "ensemble_conf": 0.0},
        "context":  {"enabled": False, "detections": [], "risk_objects": []},
        "risk":     {"severity": "NONE", "score": 0, "color": "#6b7280",
                     "reasoning": reasons, "actions": ["No action required."],
                     "fire_detected": False, "smoke_detected": False,
                     "context_objects": [], "high_risk_objects": [],
                     "ensemble_verdict": "NONE", "consensus_tier": "NONE",
                     "cross_confirmed": False, "models_agreed": 0},
        "original_image_b64":  encode_raw_base64(raw_bytes),
        "original_mime":       mime,
        "annotated_image_b64": encode_raw_base64(raw_bytes),
        "annotated_mime":      mime,
        "veto_applied": True,
        "veto_reason":  " | ".join(reasons),
        "lime": None, "shap": None,
    }


@app.get("/")
def root():
    return {"message": "FireXAI API v2 running", "docs": "/docs"}

@app.get("/status")
def status():
    import torch
    return {"api": "online", "device": registry.device,
            "cuda_available": torch.cuda.is_available(),
            "models": registry.status(),
            "ensemble_voters": registry.active_ensemble_count}

@app.get("/diagnostics")
def diagnostics():
    return {"model_classes": get_all_model_classes(registry)}


@app.post("/detect")
async def detect(
    file:         UploadFile = File(...),
    fire_conf:    float      = Form(0.30),
    context_conf: float      = Form(0.30),
):
    _validate(file)
    img_bgr, raw_bytes = await _read(file)

    color_analysis = color_guard_analyze(img_bgr)
    if color_analysis["guard_triggered"]:
        logger.info("Color guard triggered on /detect — skipping model inference")
        return JSONResponse(_empty_response(
            raw_bytes, file.content_type,
            ["Color guard: " + r for r in color_analysis["reasons"]]
        ))

    ensemble_result, context_result = ensemble_detector.predict(
        img_bgr, fire_conf=fire_conf, context_conf=context_conf)
    vetoed, veto_reason, ensemble_result = apply_context_veto(ensemble_result, context_result)
    if vetoed:
        logger.info(f"Context veto: {veto_reason}")
    risk          = risk_engine.assess(ensemble_result, context_result)
    annotated_pil = draw_boxes_pil(img_bgr, _build_boxes(ensemble_result, context_result))

    return JSONResponse({
        "ensemble":            ensemble_result.to_dict(),
        "context":             context_result.to_dict(),
        "risk":                risk.to_dict(),
        "veto_applied":        vetoed,
        "veto_reason":         veto_reason,
        "original_image_b64":  encode_raw_base64(raw_bytes),
        "original_mime":       file.content_type,
        "annotated_image_b64": encode_pil_base64(annotated_pil),
        "annotated_mime":      "image/png",
    })


@app.post("/explain/lime")
async def explain_lime(file: UploadFile = File(...), lime_samples: int = Form(150)):
    _validate(file)
    img_bgr, _ = await _read(file)
    result = lime_explainer.explain(bgr_to_rgb(img_bgr), num_samples=lime_samples)
    if "error" in result:
        raise HTTPException(500, result["error"])
    return JSONResponse(result)


@app.post("/explain/shap")
async def explain_shap(file: UploadFile = File(...), shap_samples: int = Form(500)):
    _validate(file)
    img_bgr, _ = await _read(file)
    result = shap_explainer.explain(bgr_to_rgb(img_bgr), max_evals=shap_samples)
    if "error" in result:
        raise HTTPException(500, result["error"])
    return JSONResponse(result)


@app.post("/analyze")
async def analyze(
    file:         UploadFile = File(...),
    run_lime:     str        = Form("0"),
    run_shap:     str        = Form("0"),
    fire_conf:    float      = Form(0.30),
    context_conf: float      = Form(0.30),
    lime_samples: int        = Form(150),
    shap_samples: int        = Form(200),
):
    _validate(file)
    do_lime = _parse_bool(run_lime)
    do_shap = _parse_bool(run_shap)

    img_bgr, raw_bytes = await _read(file)
    img_rgb = bgr_to_rgb(img_bgr)
    mime    = file.content_type

    # ── 1. Color guard — fast pre-check, skips models for obvious non-fire ──
    color_analysis = color_guard_analyze(img_bgr)
    if color_analysis["guard_triggered"]:
        logger.info("Color guard triggered — skipping model inference")
        return JSONResponse(_empty_response(
            raw_bytes, mime,
            ["Color guard: " + r for r in color_analysis["reasons"]]
        ))

    # ── 2. Run ensemble detection ──────────────────────────────────────────
    ensemble_result, context_result = ensemble_detector.predict(
        img_bgr, fire_conf=fire_conf, context_conf=context_conf)

    # ── 3. Context veto ────────────────────────────────────────────────────
    vetoed, veto_reason, ensemble_result = apply_context_veto(ensemble_result, context_result)
    if vetoed:
        logger.info(f"Context veto: {veto_reason}")

    # ── 4. Risk assessment ─────────────────────────────────────────────────
    risk          = risk_engine.assess(ensemble_result, context_result)
    annotated_pil = draw_boxes_pil(img_bgr, _build_boxes(ensemble_result, context_result))

    response = {
        "ensemble":            ensemble_result.to_dict(),
        "context":             context_result.to_dict(),
        "risk":                risk.to_dict(),
        "veto_applied":        vetoed,
        "veto_reason":         veto_reason,
        "original_image_b64":  encode_raw_base64(raw_bytes),
        "original_mime":       mime,
        "annotated_image_b64": encode_pil_base64(annotated_pil),
        "annotated_mime":      "image/png",
        "lime": None,
        "shap": None,
    }

    # ── 5. XAI — only if real surviving (non-vetoed) detections exist ─────
    if do_lime and ensemble_result.detections:
        response["lime"] = lime_explainer.explain(img_rgb, num_samples=lime_samples)

    if do_shap and ensemble_result.detections:
        response["shap"] = shap_explainer.explain(img_rgb, max_evals=shap_samples)

    return JSONResponse(response)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=os.getenv("FIREXAI_RELOAD", "0") == "1",
    )
