"""
FireXAI v2 — From-Scratch Training & Evaluation Pipeline (Adam + Reconfigured Hyperparameters)
----------------------------------------------------------------------------------------------
Implements every experimental revision from the supervisor review meeting:
  1. Full data integrity, background-only removal (fire & smoke only), and
     zero-leakage / augmentation-leak verification via audit_dataset.py.
  2. Explicit Adam optimizer (configurable Adam / AdamW) with Adam-calibrated
     learning rate (lr0=0.001, not SGD's 0.01!).
  3. Reconfigured fire/smoke-specific YOLO hyperparameters:
       - Conservative HSV jitter (hsv_h=0.010, hsv_s=0.40, hsv_v=0.30) so flame
         hue and smoke saturation stay physically realistic
       - No vertical flip (flipud=0.0 — fire & smoke rise upward)
       - Low MixUp (0.05) & Erasing (0.10), copy_paste=0.0 (bbox-only dataset)
       - Mosaic=0.8 disabled for the final 15 epochs (close_mosaic=15)
       - All augmentations applied on-the-fly to the training split ONLY
  4. Single held-out test evaluation using the best validation checkpoint
     (selected strictly on val mAP@0.5:0.95).

Usage (Local / HPC / Kaggle):
    python train_firexai_v2.py ^
        --raw-dir "/kaggle/input/datasets/fawad1khan111/saadsd" ^
        --work-dir "/kaggle/working/firexai_v2" ^
        --model "yolo26s.pt" ^
        --optimizer "Adam" ^
        --epochs 100 ^
        --batch 32
"""
import argparse
import json
import sys
import time
from pathlib import Path

from ultralytics import YOLO

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from audit_dataset import run_audit_and_build


def build_hyperparameters(
    optimizer: str = "Adam",
    epochs: int = 100,
    batch: int = 32,
    imgsz: int = 640,
    lr0: float = 0.001,
    seed: int = 42,
    workers: int = 4,
    device: str = "0",
) -> dict:
    """
    Reconfigured YOLO hyperparameters tailored specifically for Fire & Smoke
    detection with the Adam optimizer.
    """
    return {
        # Optimization (reconfigured for Adam: lr0=1e-3 instead of SGD's 1e-2)
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": 0.01,
        "momentum": 0.9,         # beta1 for Adam / AdamW
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.01,
        "cos_lr": True,

        # Schedule & reproducibility
        "epochs": epochs,
        "patience": 25,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "deterministic": True,
        "amp": True,
        "workers": workers,
        "device": device,

        # Loss weights (note: in YOLO26 reg_max=1, 'dfl' scales normalized L1 box loss)
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,

        # Fire & smoke–safe on-the-fly training augmentations (train split ONLY)
        "hsv_h": 0.010,          # gentle hue shift preserves orange/red flame vs background
        "hsv_s": 0.40,           # moderate saturation preserves grey/white smoke cues
        "hsv_v": 0.30,           # moderate brightness for day/dusk scenes
        "degrees": 5.0,          # subtle camera roll
        "translate": 0.10,
        "scale": 0.50,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,           # NEVER flip vertically (smoke/flames rise upward)
        "fliplr": 0.50,
        "mosaic": 0.80,
        "close_mosaic": 15,      # final 15 epochs settle on clean, un-mosaicked frames
        "mixup": 0.05,           # low mixup avoids ghost semi-transparent flame artifacts
        "copy_paste": 0.0,       # disabled for bbox-only detection dataset
        "erasing": 0.10,         # low erasing avoids deleting small distant fire/smoke plumes
        "auto_augment": None,
    }


def run_experiment(args):
    work_dir: Path = args.work_dir.resolve()
    clean_dir = work_dir / ("clean_with_bg" if args.keep_background else "clean_fire_smoke_only")
    runs_dir = work_dir / "runs"
    work_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Audit, background-filter, deduplicate, and verify zero leakage ──
    summary_file = clean_dir / "leakage_verification_summary.json"
    if args.reuse_clean and summary_file.exists() and (clean_dir / "data.yaml").exists():
        print(f"Reusing verified clean dataset at {clean_dir}")
        audit_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    else:
        audit_summary = run_audit_and_build(
            raw_dir=args.raw_dir,
            out_dir=clean_dir,
            remove_background=not args.keep_background,
            val_ratio=args.val_ratio,
            dhash_threshold=args.dhash_threshold,
            seed=args.seed,
        )
    data_yaml = Path(audit_summary["data_yaml"])

    # ── 2. Build & persist reconfigured hyperparameters ────────────────────
    hparams = build_hyperparameters(
        optimizer=args.optimizer,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        seed=args.seed,
        workers=args.workers,
        device=args.device,
    )
    (work_dir / "hyperparameters_reconfigured.json").write_text(
        json.dumps(hparams, indent=2), encoding="utf-8"
    )

    if args.audit_only:
        print("Audit-only mode enabled. Skipping model training.")
        return

    # ── 3. Train from scratch (pretrained COCO backbone or raw YAML) ───────
    run_name = f"{Path(args.model).stem}_{args.optimizer.lower()}_{'withbg' if args.keep_background else 'firesmoke_only'}"
    print(f"\nStarting training run: {run_name}")
    print(json.dumps(hparams, indent=2))

    model = YOLO(args.model)
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        pretrained=not args.from_random_init,
        plots=True,
        **hparams,
    )
    train_minutes = (time.perf_counter() - t0) / 60.0

    # ── 4. Single held-out test evaluation on best validation checkpoint ───
    best_weights = runs_dir / run_name / "weights" / "best.pt"
    print(f"\nEvaluating best validation checkpoint on held-out test split: {best_weights}")
    best_model = YOLO(str(best_weights))
    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_dir),
        name=f"{run_name}_test_eval",
        exist_ok=True,
        plots=True,
    )

    per_class_ap50 = [float(v) for v in test_metrics.box.ap50] if hasattr(test_metrics.box, "ap50") else []
    results_summary = {
        "run_name": run_name,
        "model": args.model,
        "from_random_init": args.from_random_init,
        "remove_background": not args.keep_background,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "train_minutes": round(train_minutes, 2),
        "best_weights": str(best_weights),
        "dataset_counts": audit_summary["final_counts"],
        "zero_leakage_verified": audit_summary["post_split_zero_leakage_verification"],
        "test_metrics": {
            "precision": round(float(test_metrics.box.mp), 4),
            "recall": round(float(test_metrics.box.mr), 4),
            "mAP50": round(float(test_metrics.box.map50), 4),
            "mAP50_95": round(float(test_metrics.box.map), 4),
            "smoke_AP50": round(per_class_ap50[0], 4) if len(per_class_ap50) > 0 else None,
            "fire_AP50": round(per_class_ap50[1], 4) if len(per_class_ap50) > 1 else None,
            "inference_ms": round(float(test_metrics.speed.get("inference", 0.0)), 2),
        },
    }
    (work_dir / "test_metrics.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

    tm = results_summary["test_metrics"]
    md = "\n".join([
        f"# FireXAI v2 Experiment Summary — `{run_name}`",
        "",
        f"- **Dataset mode:** `{'Background retained' if args.keep_background else 'Fire & Smoke only (background removed)'}`",
        f"- **Splits:** train={audit_summary['final_counts']['train']}, val={audit_summary['final_counts']['val']}, test={audit_summary['final_counts']['test']}",
        f"- **Zero-leakage verified:** `{audit_summary['post_split_zero_leakage_verification']}`",
        f"- **Optimizer / LR:** `{args.optimizer}` (`lr0={args.lr0}`, cosine schedule)",
        f"- **Training time:** `{results_summary['train_minutes']} min`",
        "",
        "## Held-Out Test Metrics",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Precision | {tm['precision']:.4f} |",
        f"| Recall | {tm['recall']:.4f} |",
        f"| mAP@0.5 | {tm['mAP50']:.4f} |",
        f"| mAP@0.5:0.95 | {tm['mAP50_95']:.4f} |",
        f"| Smoke AP@0.5 | {tm['smoke_AP50']} |",
        f"| Fire AP@0.5 | {tm['fire_AP50']} |",
        f"| Inference (ms/img) | {tm['inference_ms']:.2f} |",
    ]) + "\n"
    (work_dir / "test_metrics_summary.md").write_text(md, encoding="utf-8")
    print(f"\nDone! Results written to {work_dir / 'test_metrics_summary.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI v2 From-Scratch Training Pipeline (Adam + Zero-Leakage)")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Raw D-Fire dataset path")
    parser.add_argument("--work-dir", type=Path, default=Path("firexai_v2_experiment"))
    parser.add_argument("--model", type=str, default="yolo26s.pt", help="YOLO weights or architecture yaml (e.g. yolo26s.pt or yolo26s.yaml)")
    parser.add_argument("--from-random-init", action="store_true", help="Train from random weights instead of COCO pretraining")
    parser.add_argument("--optimizer", type=str, default="Adam", choices=["Adam", "AdamW", "SGD"])
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate (0.001 recommended for Adam/AdamW)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--dhash-threshold", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--keep-background", action="store_true", help="Retain background-only images instead of filtering to fire/smoke only")
    parser.add_argument("--reuse-clean", action="store_true", help="Reuse existing verified clean dataset if present")
    parser.add_argument("--audit-only", action="store_true", help="Only run leakage audit & dataset build without training")
    run_experiment(parser.parse_args())
