"""
FireXAI Benchmark — W2 / §5.6.1: Controlled Ensemble & Floor-Rule Ablation
--------------------------------------------------------------------------
Evaluates individual models, naive union, flat majority vote, the agreement-
dependent floor rule (vote.py), and the full pipeline (color guard + floor +
context veto) on a YOLO-formatted dataset (e.g. D-Fire test split).

Usage:
    python benchmarks/benchmark_ensemble.py ^
        --images-dir "path/to/test/images" ^
        --labels-dir "path/to/test/labels" ^
        --output-dir "benchmarks/results/ensemble"
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from config import settings
from detectors.context_detector import ContextDetector
from detectors.fire_detector import FireSmokeDetector
from ensemble.color_guard import analyze_image as color_guard_analyze
from ensemble.context_veto import apply_context_veto
from ensemble.iou import compute_iou, merge_boxes
from ensemble.vote import (
    EnsembleDetection,
    EnsembleResult,
    EnsembleVoter,
    ModelInput,
    _FIRE_LABELS,
    _SMOKE_LABELS,
    _is_fire,
    _is_hazard,
    _is_smoke,
    IOU_THRESHOLD,
)
from utils.model_registry import registry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def canonical_class(label: str) -> Optional[str]:
    if label in _SMOKE_LABELS or label.lower() in {"smoke", "smog", "haze", "fumes"}:
        return "smoke"
    if label in _FIRE_LABELS or label.lower() in {"fire", "flame", "wildfire"}:
        return "fire"
    return None


def load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Read YOLO label file (class 0=smoke, class 1=fire) -> pixel xyxy boxes."""
    if not label_path.exists():
        return []
    boxes = []
    class_map = {0: "smoke", 1: "fire"}
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        label = class_map.get(cls_id)
        if label:
            boxes.append({"label": label, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return boxes


def cluster_raw_inputs(model_inputs: list[ModelInput]) -> list[list[tuple[dict, ModelInput]]]:
    """Greedy cross-model clustering matching vote.py (max 1 box per model per cluster)."""
    all_dets = []
    for inp in model_inputs:
        for d in inp.detections:
            if _is_hazard(d.get("label", "")):
                all_dets.append((d, inp))

    clusters = []
    used = [False] * len(all_dets)
    for i, (det_i, inp_i) in enumerate(all_dets):
        if used[i]:
            continue
        cluster = [(det_i, inp_i)]
        seen_models = {inp_i.name}
        used[i] = True
        for j, (det_j, inp_j) in enumerate(all_dets):
            if used[j] or i == j or inp_j.name in seen_models:
                continue
            if compute_iou(det_i, det_j) >= IOU_THRESHOLD:
                cluster.append((det_j, inp_j))
                seen_models.add(inp_j.name)
                used[j] = True
        clusters.append(cluster)
    return clusters


def ablate_vote(model_inputs: list[ModelInput], min_votes: int, flat_floor: float) -> list[dict]:
    """Simple baseline aggregator (union when min_votes=1; flat majority when min_votes>=2)."""
    clusters = cluster_raw_inputs(model_inputs)
    out = []
    for cluster in clusters:
        if len(cluster) < min_votes:
            continue
        total_w = sum(inp.weight for _, inp in cluster)
        raw_conf = sum(d["confidence"] * inp.weight for d, inp in cluster) / total_w
        if raw_conf < flat_floor:
            continue
        merged = cluster[0][0].copy()
        for det, _ in cluster[1:]:
            merged = merge_boxes(merged, det)
        labels = [d["label"] for d, _ in cluster]
        label = next((l for l in labels if _is_fire(l)), labels[0])
        out.append({
            "label": canonical_class(label) or label.lower(),
            "confidence": raw_conf,
            "x1": merged["x1"], "y1": merged["y1"],
            "x2": merged["x2"], "y2": merged["y2"],
        })
    return out


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard all-point interpolated Average Precision (VOC2010+/COCO style)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


class MetricAccumulator:
    def __init__(self, iou_thresh: float = 0.50):
        self.iou_thresh = iou_thresh
        self.records: dict[str, list[tuple[float, int]]] = {"fire": [], "smoke": []}
        self.gt_count: dict[str, int] = {"fire": 0, "smoke": 0}
        self.bg_total = 0
        self.bg_false_alarms = 0

    def update(self, preds: list[dict], gts: list[dict]):
        if not gts:
            self.bg_total += 1
            if preds:
                self.bg_false_alarms += 1

        for cls in ("fire", "smoke"):
            cls_gts = [g for g in gts if g["label"] == cls]
            cls_preds = sorted(
                [p for p in preds if canonical_class(p["label"]) == cls],
                key=lambda x: x["confidence"],
                reverse=True,
            )
            self.gt_count[cls] += len(cls_gts)
            matched = [False] * len(cls_gts)

            for p in cls_preds:
                best_iou = 0.0
                best_idx = -1
                for idx, g in enumerate(cls_gts):
                    if matched[idx]:
                        continue
                    iou = compute_iou(p, g)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_iou >= self.iou_thresh and best_idx >= 0:
                    matched[best_idx] = True
                    self.records[cls].append((p["confidence"], 1))
                else:
                    self.records[cls].append((p["confidence"], 0))

    def summarize(self) -> dict:
        out = {}
        aps = []
        tot_tp = tot_fp = tot_gt = 0
        for cls in ("fire", "smoke"):
            recs = sorted(self.records[cls], key=lambda x: x[0], reverse=True)
            n_gt = self.gt_count[cls]
            if recs:
                tps = np.cumsum([r[1] for r in recs], dtype=float)
                fps = np.cumsum([1 - r[1] for r in recs], dtype=float)
                tp = int(tps[-1])
                fp = int(fps[-1])
                precs = tps / np.maximum(tps + fps, 1e-9)
                recalls = tps / max(n_gt, 1)
                ap = compute_ap(recalls, precs) if n_gt > 0 else 0.0
            else:
                tp = fp = 0
                ap = 0.0
            fn = n_gt - tp
            p = tp / max(tp + fp, 1)
            r = tp / max(n_gt, 1)
            f1 = 2 * p * r / max(p + r, 1e-9)
            out[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1, "ap50": ap}
            aps.append(ap)
            tot_tp += tp
            tot_fp += fp
            tot_gt += n_gt

        tot_fn = tot_gt - tot_tp
        tot_p = tot_tp / max(tot_tp + tot_fp, 1)
        tot_r = tot_tp / max(tot_gt, 1)
        tot_f1 = 2 * tot_p * tot_r / max(tot_p + tot_r, 1e-9)
        far = self.bg_false_alarms / max(self.bg_total, 1)
        out["overall"] = {
            "tp": tot_tp, "fp": tot_fp, "fn": tot_fn,
            "precision": tot_p, "recall": tot_r, "f1": tot_f1,
            "map50": float(np.mean(aps)),
            "bg_images": self.bg_total,
            "bg_false_alarms": self.bg_false_alarms,
            "bg_far": far,
        }
        return out


def run_benchmark(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    fire_conf: float = 0.30,
    context_conf: float = 0.30,
    iou_match: float = 0.50,
    max_images: Optional[int] = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    registry.load_all()

    slots = [
        ("combined_fire_smoke", registry.combined_model, settings.COMBINED_MODEL_WEIGHT),
        (settings.FIRE_ONLY_MODEL_NAME, registry.fire_only_model, settings.FIRE_ONLY_MODEL_WEIGHT),
        (settings.SMOKE_ONLY_MODEL_NAME, registry.smoke_only_model, settings.SMOKE_ONLY_MODEL_WEIGHT),
        (settings.EXTRA_MODEL_1_NAME, registry.extra_model_1, settings.EXTRA_MODEL_1_WEIGHT),
        (settings.EXTRA_MODEL_2_NAME, registry.extra_model_2, settings.EXTRA_MODEL_2_WEIGHT),
    ]
    active_detectors = [
        (name, FireSmokeDetector(model), weight)
        for name, model, weight in slots if model is not None
    ]
    context_detector = ContextDetector(registry.context_model)
    voter = EnsembleVoter()

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if max_images:
        image_paths = image_paths[:max_images]

    strategies = [name for name, _, _ in active_detectors] + [
        "ensemble_naive_union",
        "ensemble_flat_majority_2plus",
        "ensemble_floor_rule",
        "full_pipeline_guard_floor_veto",
    ]
    acc = {s: MetricAccumulator(iou_thresh=iou_match) for s in strategies}

    print(f"Evaluating {len(image_paths)} images across {len(active_detectors)} active voters...")
    for idx, img_path in enumerate(image_paths, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        gts = load_yolo_gt(labels_dir / f"{img_path.stem}.txt", w, h)

        # Stage 1: Color guard check
        guard = color_guard_analyze(img_bgr)
        ctx_res = context_detector.predict(img_bgr, conf=context_conf)

        model_inputs = []
        for name, det, weight in active_detectors:
            res = det.predict(img_bgr, conf=fire_conf)
            dets = [d.to_dict() for d in res.detections]
            model_inputs.append(ModelInput(name=name, detections=dets, weight=weight, active=True))
            acc[name].update(dets, gts)

        # Ablation 1: Naive union (any 1+ model)
        union_preds = ablate_vote(model_inputs, min_votes=1, flat_floor=fire_conf)
        acc["ensemble_naive_union"].update(union_preds, gts)

        # Ablation 2: Flat majority (>= 2 models, no tiered floor)
        maj_preds = ablate_vote(model_inputs, min_votes=2, flat_floor=fire_conf)
        acc["ensemble_flat_majority_2plus"].update(maj_preds, gts)

        # Ablation 3: Agreement-dependent floor rule (vote.py)
        ens_res = voter.vote(model_inputs)
        floor_preds = [d.to_dict() for d in ens_res.detections]
        acc["ensemble_floor_rule"].update(floor_preds, gts)

        # Ablation 4: Full pipeline (color guard + floor rule + context veto)
        if guard["guard_triggered"]:
            full_preds = []
        else:
            _, _, vetoed_res = apply_context_veto(ens_res, ctx_res)
            full_preds = [d.to_dict() for d in vetoed_res.detections]
        acc["full_pipeline_guard_floor_veto"].update(full_preds, gts)

        if idx % 50 == 0 or idx == len(image_paths):
            print(f"  Processed {idx}/{len(image_paths)} images")

    # Write CSV & Markdown summary
    csv_path = output_dir / "ensemble_ablation.csv"
    md_path = output_dir / "ensemble_ablation_summary.md"
    rows = []
    for s in strategies:
        m = acc[s].summarize()
        ov, fi, sm = m["overall"], m["fire"], m["smoke"]
        rows.append({
            "strategy": s,
            "precision": round(ov["precision"], 4),
            "recall": round(ov["recall"], 4),
            "f1": round(ov["f1"], 4),
            "mAP50": round(ov["map50"], 4),
            "fire_AP50": round(fi["ap50"], 4),
            "smoke_AP50": round(sm["ap50"], 4),
            "TP": ov["tp"], "FP": ov["fp"], "FN": ov["fn"],
            "bg_images": ov["bg_images"],
            "bg_false_alarms": ov["bg_false_alarms"],
            "bg_FAR": round(ov["bg_far"], 4),
        })

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Controlled Ensemble & Floor-Rule Ablation (W2 / §5.6.1)",
        "",
        f"- Images evaluated: {len(image_paths)}",
        f"- Fire confidence gate: {fire_conf} | Context confidence: {context_conf} | Match IoU: {iou_match}",
        "",
        "| Strategy | Precision | Recall | F1 | mAP@0.5 | Fire AP@0.5 | Smoke AP@0.5 | TP | FP | FN | Bg FAR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['mAP50']:.4f} | {r['fire_AP50']:.4f} | {r['smoke_AP50']:.4f} | "
            f"{r['TP']} | {r['FP']} | {r['FN']} | {r['bg_FAR']:.4f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved:\n  {csv_path}\n  {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI Ensemble & Floor-Rule Ablation Benchmark (W2)")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of test images")
    parser.add_argument("--labels-dir", type=Path, required=True, help="Directory of YOLO .txt labels")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_DIR / "benchmarks" / "results" / "ensemble")
    parser.add_argument("--fire-conf", type=float, default=0.30)
    parser.add_argument("--context-conf", type=float, default=0.30)
    parser.add_argument("--iou-match", type=float, default=0.50)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()
    os.chdir(BACKEND_DIR)
    run_benchmark(
        args.images_dir, args.labels_dir, args.output_dir,
        fire_conf=args.fire_conf, context_conf=args.context_conf,
        iou_match=args.iou_match, max_images=args.max_images,
    )
