"""
FireXAI Benchmark — W11 / §5.6.3: XAI Faithfulness (Deletion & Insertion AUC)
-----------------------------------------------------------------------------
Measures faithfulness of LIME and SHAP attribution maps against a random
ranking baseline using standard deletion and insertion curves (Petsiuk et al.):
  - Deletion AUC  (lower is better): progressively blur top-k% attributed pixels
  - Insertion AUC (higher is better): progressively reveal top-k% attributed pixels
    from a blurred baseline image

Usage:
    python benchmarks/benchmark_xai_faithfulness.py ^
        --images-dir "path/to/fire_test_images" ^
        --max-images 20 ^
        --lime-samples 150 ^
        --shap-samples 200 ^
        --output-dir "benchmarks/results/xai"
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import torch  # import before cv2/matplotlib/shap on Windows to avoid c10.dll WinError 1114
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from explainers.lime_explainer import LIMEExplainer
from explainers.shap_explainer import SHAPExplainer
from utils.model_registry import registry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def score_hazard_conf(model, img_rgb: np.ndarray) -> float:
    """Return max fire/smoke detection confidence from the combined model."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    r = model.predict(bgr, verbose=False, conf=0.01)
    if not r or not r[0].boxes:
        return 0.0
    return float(max(float(b.conf[0]) for b in r[0].boxes))


def compute_lime_saliency(lime_exp: LIMEExplainer, img_rgb: np.ndarray, num_samples: int) -> np.ndarray:
    """Return (H, W) pixel importance map from LIME superpixel weights (for positive class 1)."""
    explanation = lime_exp.explainer.explain_instance(
        img_rgb.astype(np.float64) / 255.0,
        lime_exp._predict_fn,
        labels=(1,),
        top_labels=None,
        hide_color=0,
        num_samples=num_samples,
    )
    segments = explanation.segments
    weights = dict(explanation.local_exp.get(1, []))
    saliency = np.zeros(segments.shape, dtype=np.float32)
    for seg_id, w in weights.items():
        saliency[segments == seg_id] = float(w)
    return saliency


def compute_shap_saliency(shap_exp: SHAPExplainer, img_rgb: np.ndarray, max_evals: int) -> np.ndarray:
    """Return (H, W) pixel importance map from SHAP values resized to original image."""
    orig_h, orig_w = img_rgb.shape[:2]
    max_side = 224
    scale = min(max_side / orig_h, max_side / orig_w, 1.0)
    small = cv2.resize(img_rgb, (int(orig_w * scale), int(orig_h * scale)))
    img_float = small.astype(np.float32) / 255.0

    # Score combined max hazard confidence (fire or smoke)
    def predict_fn(images: np.ndarray) -> np.ndarray:
        out = []
        for img in images:
            rgb_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            out.append([score_hazard_conf(shap_exp.model, rgb_u8)])
        return np.array(out, dtype=np.float32)

    masker = shap.maskers.Image("blur(8,8)", img_float.shape)
    explainer = shap.Explainer(predict_fn, masker)
    sv = explainer(img_float[np.newaxis], max_evals=max_evals, batch_size=8)
    vals = np.squeeze(sv.values)
    if vals.ndim == 4:
        vals = vals[:, :, :, 0]
    if vals.ndim == 3:
        vals = vals.mean(axis=2)
    return cv2.resize(vals.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


def deletion_insertion_curves(
    model,
    img_rgb: np.ndarray,
    saliency: np.ndarray,
    steps: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate confidence across fractions 0/steps .. steps/steps.
    Returns (fractions, deletion_scores, insertion_scores).
    """
    h, w = img_rgb.shape[:2]
    blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
    flat_order = np.argsort(-saliency.reshape(-1))  # descending importance
    n_pix = h * w

    fracs = np.linspace(0.0, 1.0, steps + 1)
    del_scores = []
    ins_scores = []

    for frac in fracs:
        k = int(round(frac * n_pix))
        mask = np.zeros(n_pix, dtype=bool)
        if k > 0:
            mask[flat_order[:k]] = True
        mask_2d = mask.reshape(h, w, 1)

        # Deletion: replace top-k% important pixels with blurred baseline
        del_img = np.where(mask_2d, blurred, img_rgb)
        del_scores.append(score_hazard_conf(model, del_img))

        # Insertion: reveal top-k% important pixels onto blurred baseline
        ins_img = np.where(mask_2d, img_rgb, blurred)
        ins_scores.append(score_hazard_conf(model, ins_img))

    return fracs, np.array(del_scores, dtype=float), np.array(ins_scores, dtype=float)


def run_benchmark(
    images_dir: Path,
    output_dir: Path,
    max_images: int = 20,
    steps: int = 10,
    lime_samples: int = 150,
    shap_samples: int = 200,
    min_base_conf: float = 0.30,
    seed: int = 42,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    registry.load_all()
    model = registry.combined_model
    if model is None:
        raise SystemExit("Slot 1 combined model failed to load.")

    lime_exp = LIMEExplainer(model)
    shap_exp = SHAPExplainer(model)

    candidates = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    methods = ("LIME", "SHAP", "Random")
    all_del = {m: [] for m in methods}
    all_ins = {m: [] for m in methods}
    per_image_rows = []
    evaluated = 0
    fracs = np.linspace(0.0, 1.0, steps + 1)

    for img_path in candidates:
        if evaluated >= max_images:
            break
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        base_conf = score_hazard_conf(model, img_rgb)
        if base_conf < min_base_conf:
            continue

        evaluated += 1
        print(f"[{evaluated}/{max_images}] {img_path.name} (base conf={base_conf:.3f})")

        maps = {
            "LIME": compute_lime_saliency(lime_exp, img_rgb, lime_samples),
            "SHAP": compute_shap_saliency(shap_exp, img_rgb, shap_samples),
            "Random": rng.random(img_rgb.shape[:2], dtype=np.float32),
        }

        row = {"image": img_path.name, "base_conf": round(base_conf, 4)}
        for m in methods:
            fracs, d_curve, i_curve = deletion_insertion_curves(model, img_rgb, maps[m], steps=steps)
            d_auc = float(np.trapezoid(d_curve, fracs) if hasattr(np, "trapezoid") else np.trapz(d_curve, fracs))
            i_auc = float(np.trapezoid(i_curve, fracs) if hasattr(np, "trapezoid") else np.trapz(i_curve, fracs))
            all_del[m].append(d_curve)
            all_ins[m].append(i_curve)
            row[f"{m}_del_auc"] = round(d_auc, 4)
            row[f"{m}_ins_auc"] = round(i_auc, 4)
        per_image_rows.append(row)

    if evaluated == 0:
        raise SystemExit(f"No images in {images_dir} exceeded base confidence {min_base_conf}.")

    # Save per-image CSV
    csv_path = output_dir / "xai_faithfulness_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    # Save mean curves & summary markdown
    md_lines = [
        "# XAI Faithfulness Benchmark — Deletion & Insertion AUC (W11 / §5.6.3)",
        "",
        f"- True-positive images evaluated: {evaluated}",
        f"- LIME samples: {lime_samples} | SHAP max_evals: {shap_samples} | Steps: {steps}",
        "",
        "| Method | Mean Deletion AUC (lower = better) | Mean Insertion AUC (higher = better) |",
        "| --- | ---: | ---: |",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for m in methods:
        mean_del = np.mean(all_del[m], axis=0)
        mean_ins = np.mean(all_ins[m], axis=0)
        del_auc = float(np.trapezoid(mean_del, fracs) if hasattr(np, "trapezoid") else np.trapz(mean_del, fracs))
        ins_auc = float(np.trapezoid(mean_ins, fracs) if hasattr(np, "trapezoid") else np.trapz(mean_ins, fracs))
        md_lines.append(f"| {m} | {del_auc:.4f} | {ins_auc:.4f} |")
        axes[0].plot(fracs * 100, mean_del, marker="o", label=f"{m} (AUC={del_auc:.3f})")
        axes[1].plot(fracs * 100, mean_ins, marker="o", label=f"{m} (AUC={ins_auc:.3f})")

    axes[0].set_title("Deletion Curve (lower AUC = more faithful)")
    axes[0].set_xlabel("Top-k% pixels blurred")
    axes[0].set_ylabel("Model hazard confidence")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Insertion Curve (higher AUC = more faithful)")
    axes[1].set_xlabel("Top-k% pixels revealed")
    axes[1].set_ylabel("Model hazard confidence")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / "xai_faithfulness_curves.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    md_path = output_dir / "xai_faithfulness_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved:\n  {csv_path}\n  {md_path}\n  {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI Deletion/Insertion Faithfulness Benchmark (W11)")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=BACKEND_DIR / "benchmarks" / "results" / "xai")
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lime-samples", type=int, default=150)
    parser.add_argument("--shap-samples", type=int, default=200)
    parser.add_argument("--min-base-conf", type=float, default=0.30)
    args = parser.parse_args()
    os.chdir(BACKEND_DIR)
    run_benchmark(
        args.images_dir, args.output_dir,
        max_images=args.max_images, steps=args.steps,
        lime_samples=args.lime_samples, shap_samples=args.shap_samples,
        min_base_conf=args.min_base_conf,
    )
