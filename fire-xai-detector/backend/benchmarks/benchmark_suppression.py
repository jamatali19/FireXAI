"""
FireXAI Benchmark — W10 / §5.6.2: Hard-Negative Per-Stage Suppression Rates
---------------------------------------------------------------------------
Evaluates each suppression stage independently and sequentially on a hard-
negative image corpus (plus optional synthetic degenerate inputs):
  Stage 1: Color Guard (pre-inference degenerate input filter)
  Stage 2: Agreement-Dependent Vote Floor (in-vote suppression)
  Stage 3: Context Veto (post-vote COCO false-trigger overlap filter)

Directory layout for --negatives-dir:
  Either flat folder of negative images, OR categorized subfolders:
    hard_negatives/
      solid_colors/
      fruit_warm/
      sunsets/
      traffic_lights/

Usage:
    python benchmarks/benchmark_suppression.py ^
        --negatives-dir "path/to/hard_negatives" ^
        --include-synthetic ^
        --output-dir "benchmarks/results/suppression"
"""
import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from detectors.ensemble_detector import EnsembleDetector
from ensemble.color_guard import analyze_image as color_guard_analyze
from ensemble.context_veto import apply_context_veto
from utils.model_registry import registry

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_synthetic_negatives() -> list[tuple[str, str, np.ndarray]]:
    """Standard degenerate inputs for verifying Stage 1 Color Guard behavior."""
    h, w = 640, 640
    samples = [
        ("synthetic_solid", "solid_orange.png", np.full((h, w, 3), (0, 140, 255), dtype=np.uint8)),
        ("synthetic_solid", "solid_red.png",    np.full((h, w, 3), (20, 30, 230), dtype=np.uint8)),
        ("synthetic_solid", "solid_yellow.png", np.full((h, w, 3), (0, 230, 255), dtype=np.uint8)),
        ("synthetic_solid", "solid_grey.png",   np.full((h, w, 3), (128, 128, 128), dtype=np.uint8)),
        ("synthetic_solid", "solid_black.png",  np.zeros((h, w, 3), dtype=np.uint8)),
    ]
    # Warm smooth gradient (low texture, tests boundary behavior)
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        grad[y, :, 0] = int(10 + 40 * (y / h))
        grad[y, :, 1] = int(80 + 110 * (y / h))
        grad[y, :, 2] = int(200 + 55 * (y / h))
    samples.append(("synthetic_gradient", "warm_sunset_gradient.png", grad))
    return samples


def collect_images(negatives_dir: Optional[Path], include_synthetic: bool) -> list[tuple[str, str, np.ndarray]]:
    items = []
    if include_synthetic:
        items.extend(make_synthetic_negatives())
    if negatives_dir and negatives_dir.exists():
        for p in sorted(negatives_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rel = p.relative_to(negatives_dir)
                category = rel.parts[0] if len(rel.parts) > 1 else "hard_negative"
                img = cv2.imread(str(p))
                if img is not None:
                    items.append((category, str(rel), img))
    return items


def run_benchmark(
    negatives_dir: Optional[Path],
    output_dir: Path,
    include_synthetic: bool = False,
    fire_conf: float = 0.30,
    context_conf: float = 0.30,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    items = collect_images(negatives_dir, include_synthetic)
    if not items:
        raise SystemExit("No negative images found. Pass --negatives-dir or --include-synthetic.")

    registry.load_all()
    detector = EnsembleDetector(registry)

    detail_rows = []
    cat_stats = defaultdict(lambda: {
        "total": 0,
        "raw_any_voter_fired": 0,
        "stage1_blocked": 0,
        "stage2_suppressed_all": 0,
        "stage3_vetoed_all": 0,
        "surviving_false_alarms": 0,
    })

    print(f"Running per-stage suppression benchmark on {len(items)} negative images...")
    for idx, (cat, name, img_bgr) in enumerate(items, 1):
        st = cat_stats[cat]
        st["total"] += 1

        # Stage 1: Color Guard
        cg = color_guard_analyze(img_bgr)
        s1_blocked = bool(cg["guard_triggered"])

        # Always run Stage 2 + 3 to measure raw triggers & unique stage contributions
        ens_res, ctx_res = detector.predict(img_bgr, fire_conf=fire_conf, context_conf=context_conf)
        raw_fired = ens_res.models_fired > 0
        if raw_fired:
            st["raw_any_voter_fired"] += 1

        s2_had_detections = len(ens_res.detections) > 0
        s2_suppressed_count = len(ens_res.suppressed)
        vetoed, veto_reason, final_res = apply_context_veto(ens_res, ctx_res)
        final_alarm = (not s1_blocked) and (len(final_res.detections) > 0)

        # Sequential pipeline attribution
        if s1_blocked:
            stopped_at = "stage1_color_guard"
            st["stage1_blocked"] += 1
        elif not raw_fired:
            stopped_at = "clean_no_raw_trigger"
        elif not s2_had_detections:
            stopped_at = "stage2_vote_floor"
            st["stage2_suppressed_all"] += 1
        elif vetoed and not final_res.detections:
            stopped_at = "stage3_context_veto"
            st["stage3_vetoed_all"] += 1
        else:
            stopped_at = "SURVIVED_FALSE_ALARM"
            st["surviving_false_alarms"] += 1

        detail_rows.append({
            "category": cat,
            "image": name,
            "stage1_color_guard": s1_blocked,
            "raw_models_fired": ens_res.models_fired,
            "stage2_suppressed_clusters": s2_suppressed_count,
            "stage2_surviving_clusters": len(ens_res.detections),
            "stage3_veto_applied": vetoed,
            "final_false_alarm": final_alarm,
            "stopped_at": stopped_at,
            "veto_reason": veto_reason,
        })

        if idx % 25 == 0 or idx == len(items):
            print(f"  Processed {idx}/{len(items)}")

    # Write per-image CSV
    csv_path = output_dir / "suppression_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    # Aggregate summary
    totals = {k: sum(v[k] for v in cat_stats.values()) for k in next(iter(cat_stats.values())).keys()}
    md_lines = [
        "# Per-Stage Suppression Benchmark on Hard Negatives (W10 / §5.6.2)",
        "",
        f"- Total negative images: {totals['total']}",
        f"- Fire confidence gate: {fire_conf} | Context confidence: {context_conf}",
        "",
        "| Category | N | Raw Voter Triggered | Blocked Stage 1 (Color Guard) | Suppressed Stage 2 (Vote Floor) | Vetoed Stage 3 (Context Veto) | Surviving False Alarms | Final FAR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, st in sorted(cat_stats.items()):
        far = st["surviving_false_alarms"] / max(st["total"], 1)
        md_lines.append(
            f"| {cat} | {st['total']} | {st['raw_any_voter_fired']} | {st['stage1_blocked']} | "
            f"{st['stage2_suppressed_all']} | {st['stage3_vetoed_all']} | "
            f"{st['surviving_false_alarms']} | {far:.4f} |"
        )
    tot_far = totals["surviving_false_alarms"] / max(totals["total"], 1)
    md_lines.append(
        f"| **TOTAL** | **{totals['total']}** | **{totals['raw_any_voter_fired']}** | "
        f"**{totals['stage1_blocked']}** | **{totals['stage2_suppressed_all']}** | "
        f"**{totals['stage3_vetoed_all']}** | **{totals['surviving_false_alarms']}** | **{tot_far:.4f}** |"
    )

    md_path = output_dir / "suppression_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved:\n  {csv_path}\n  {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI Per-Stage Hard-Negative Suppression Benchmark (W10)")
    parser.add_argument("--negatives-dir", type=Path, default=None, help="Directory of hard-negative images")
    parser.add_argument("--include-synthetic", action="store_true", help="Include synthetic solid-color & gradient inputs")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_DIR / "benchmarks" / "results" / "suppression")
    parser.add_argument("--fire-conf", type=float, default=0.30)
    parser.add_argument("--context-conf", type=float, default=0.30)
    args = parser.parse_args()
    os.chdir(BACKEND_DIR)
    run_benchmark(
        args.negatives_dir, args.output_dir,
        include_synthetic=args.include_synthetic,
        fire_conf=args.fire_conf, context_conf=args.context_conf,
    )
