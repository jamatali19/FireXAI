"""
FireXAI Benchmark — W14 / §5.6.7: Hardware-Normalised Stage Latency Benchmark
-----------------------------------------------------------------------------
Measures wall-clock latency (mean, std, p50, p95, throughput FPS) across every
stage of the FireXAI pipeline while recording exact hardware/software specs.

Usage:
    python benchmarks/benchmark_latency.py ^
        --image "path/to/sample.jpg" ^
        --runs 10 ^
        --include-xai ^
        --xai-runs 2
"""
import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import psutil
import torch
import ultralytics

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from config import settings
from detectors.context_detector import ContextDetector
from detectors.fire_detector import FireSmokeDetector
from ensemble.color_guard import analyze_image as color_guard_analyze
from ensemble.context_veto import apply_context_veto
from ensemble.vote import EnsembleVoter, ModelInput
from explainers.lime_explainer import LIMEExplainer
from explainers.shap_explainer import SHAPExplainer
from fusion.risk_engine import RiskFusionEngine
from utils.image_utils import bgr_to_rgb, draw_boxes_pil, read_image_bytes
from utils.model_registry import registry


def hardware_metadata(img_shape: tuple[int, int]) -> dict:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU only)"
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "device": registry.device,
        "gpu": gpu_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "image_resolution": f"{img_shape[1]}x{img_shape[0]}",
    }


def load_sample_image(image_path: Optional[Path]) -> tuple[np.ndarray, bytes, str]:
    if image_path and image_path.exists():
        raw = image_path.read_bytes()
        img_bgr, raw = read_image_bytes(raw)
        return img_bgr, raw, str(image_path)

    # Fallback: synthetic textured 640x480 natural-like scene (passes color guard)
    rng = np.random.default_rng(42)
    img_bgr = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode fallback sample image.")
    return img_bgr, buf.tobytes(), "synthetic_640x480_textured.jpg"


def summarize_ms(values_ms: list[float]) -> dict:
    arr = np.array(values_ms, dtype=float)
    mean = float(np.mean(arr))
    return {
        "runs": len(values_ms),
        "mean_ms": round(mean, 2),
        "std_ms": round(float(np.std(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean, 2) if mean > 0 else 0.0,
    }


def run_benchmark(
    image_path: Optional[Path],
    output_dir: Path,
    runs: int = 10,
    warmup: int = 2,
    include_xai: bool = False,
    xai_runs: int = 2,
    lime_samples: int = 150,
    shap_samples: int = 200,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    img_bgr, raw_bytes, img_label = load_sample_image(image_path)
    img_rgb = bgr_to_rgb(img_bgr)

    registry.load_all()
    meta = hardware_metadata(img_bgr.shape[:2])

    slots = [
        ("voter_1_fire_smoke", registry.combined_model, settings.COMBINED_MODEL_WEIGHT),
        (f"voter_2_{settings.FIRE_ONLY_MODEL_NAME}", registry.fire_only_model, settings.FIRE_ONLY_MODEL_WEIGHT),
        (f"voter_3_{settings.SMOKE_ONLY_MODEL_NAME}", registry.smoke_only_model, settings.SMOKE_ONLY_MODEL_WEIGHT),
        (f"voter_4_{settings.EXTRA_MODEL_1_NAME}", registry.extra_model_1, settings.EXTRA_MODEL_1_WEIGHT),
        (f"voter_5_{settings.EXTRA_MODEL_2_NAME}", registry.extra_model_2, settings.EXTRA_MODEL_2_WEIGHT),
    ]
    voters = [(n, FireSmokeDetector(m), w) for n, m, w in slots if m is not None]
    ctx_det = ContextDetector(registry.context_model)
    voter_eng = EnsembleVoter()
    risk_eng = RiskFusionEngine()

    # Warmup
    print(f"Running {warmup} warmup pass(es) on {meta['device'].upper()} ({meta['image_resolution']})...")
    for _ in range(warmup):
        for _, det, _ in voters:
            det.predict(img_bgr, conf=0.30)
        ctx_det.predict(img_bgr, conf=0.30)

    timings: dict[str, list[float]] = {
        "decode_image": [],
        "stage1_color_guard": [],
        **{n: [] for n, _, _ in voters},
        "context_yolo26x": [],
        "stage2_3_vote_veto_risk": [],
        "annotate_pil": [],
        "total_detect_pipeline_no_xai": [],
    }

    print(f"Timing {runs} measured pass(es)...")
    for _ in range(runs):
        t_total0 = time.perf_counter()

        t0 = time.perf_counter()
        decoded_bgr, _ = read_image_bytes(raw_bytes)
        timings["decode_image"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        _ = color_guard_analyze(decoded_bgr)
        timings["stage1_color_guard"].append((time.perf_counter() - t0) * 1000)

        model_inputs = []
        for name, det, weight in voters:
            t0 = time.perf_counter()
            res = det.predict(decoded_bgr, conf=0.30)
            timings[name].append((time.perf_counter() - t0) * 1000)
            model_inputs.append(ModelInput(name=name, detections=[d.to_dict() for d in res.detections], weight=weight))

        t0 = time.perf_counter()
        ctx_res = ctx_det.predict(decoded_bgr, conf=0.30)
        timings["context_yolo26x"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        ens_res = voter_eng.vote(model_inputs)
        _, _, ens_res = apply_context_veto(ens_res, ctx_res)
        _ = risk_eng.assess(ens_res, ctx_res)
        timings["stage2_3_vote_veto_risk"].append((time.perf_counter() - t0) * 1000)

        boxes = [d.to_dict() for d in ens_res.detections] + [d.to_dict() for d in ctx_res.detections]
        t0 = time.perf_counter()
        _ = draw_boxes_pil(decoded_bgr, boxes)
        timings["annotate_pil"].append((time.perf_counter() - t0) * 1000)

        timings["total_detect_pipeline_no_xai"].append((time.perf_counter() - t_total0) * 1000)

    if include_xai:
        lime_exp = LIMEExplainer(registry.combined_model)
        shap_exp = SHAPExplainer(registry.combined_model)
        timings[f"xai_lime_{lime_samples}s"] = []
        timings[f"xai_shap_{shap_samples}e"] = []
        print(f"Timing opt-in XAI ({xai_runs} run(s) each: LIME={lime_samples}, SHAP={shap_samples})...")
        for _ in range(xai_runs):
            t0 = time.perf_counter()
            _ = lime_exp.explain(img_rgb, num_samples=lime_samples)
            timings[f"xai_lime_{lime_samples}s"].append((time.perf_counter() - t0) * 1000)

            t0 = time.perf_counter()
            _ = shap_exp.explain(img_rgb, max_evals=shap_samples)
            timings[f"xai_shap_{shap_samples}e"].append((time.perf_counter() - t0) * 1000)

    rows = []
    for stage, vals in timings.items():
        s = summarize_ms(vals)
        rows.append({"stage": stage, **s})

    csv_path = output_dir / "latency_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Hardware-Normalised Latency Benchmark (W14 / §5.6.7)",
        "",
        "## Hardware & Runtime Environment",
        f"- **Image:** `{img_label}` ({meta['image_resolution']})",
        f"- **OS:** {meta['os']}",
        f"- **CPU:** {meta['cpu']} ({meta['cpu_cores_physical']} physical / {meta['cpu_cores_logical']} logical cores)",
        f"- **RAM:** {meta['ram_gb']} GB",
        f"- **Device / GPU:** {meta['device'].upper()} ({meta['gpu']})",
        f"- **Software:** Python {meta['python']} | PyTorch {meta['torch']} | Ultralytics {meta['ultralytics']}",
        "",
        "## Stage Latency Results",
        "| Stage | Runs | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | Throughput (FPS) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['stage']} | {r['runs']} | {r['mean_ms']:.2f} | {r['std_ms']:.2f} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.2f} |"
        )

    md_path = output_dir / "latency_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved:\n  {csv_path}\n  {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI Hardware-Normalised Latency Benchmark (W14)")
    parser.add_argument("--image", type=Path, default=None, help="Sample image path (defaults to synthetic 640x480)")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_DIR / "benchmarks" / "results" / "latency")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--include-xai", action="store_true")
    parser.add_argument("--xai-runs", type=int, default=2)
    parser.add_argument("--lime-samples", type=int, default=150)
    parser.add_argument("--shap-samples", type=int, default=200)
    args = parser.parse_args()
    os.chdir(BACKEND_DIR)
    run_benchmark(
        args.image, args.output_dir,
        runs=args.runs, warmup=args.warmup,
        include_xai=args.include_xai, xai_runs=args.xai_runs,
        lime_samples=args.lime_samples, shap_samples=args.shap_samples,
    )
