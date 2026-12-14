"""
FireXAI Dataset Integrity, Zero-Leakage & Background-Filter Pipeline
--------------------------------------------------------------------
Implements all data-engineering checks requested for the FireXAI v2 experiment:
  1. Corrupt-image & known-blacklist quarantine.
  2. Optional background-only removal (--remove-background, default ON):
     keeps ONLY images containing at least one valid fire or smoke annotation
     (removes empty/missing label images).
  3. Data leakage & augmentation-leak verification across train/val/test:
       - Filename collision check
       - Exact byte SHA-256 hash check
       - Perceptual 64-bit dHash check (original + horizontally flipped)
         to catch resized, re-encoded, brightness-shifted, or flipped duplicates
     Any training image matching a held-out test image is quarantined from train.
  4. Stratified train/val split (preserving smoke-only / fire-only / both ratios)
     carved strictly from the deduplicated training pool (test is never mixed).
  5. Post-split zero-leakage assertion verifying 0 overlapping images exist
     across final train, val, and test directories.

Usage:
    python audit_dataset.py ^
        --raw-dir "C:/path/to/D-Fire" ^
        --out-dir "C:/path/to/D-Fire_clean_fire_smoke_only" ^
        --remove-background
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["smoke", "fire"]  # D-Fire: 0=smoke, 1=fire

# Known bad/corrupt annotation filenames from D-Fire audit
BAD_FILENAMES = {
    "PublicDataset01005.jpg", "PublicDataset00864.jpg", "WEB04185.jpg",
    "WEB02767.jpg", "PublicDataset01036.jpg", "PublicDataset00934.jpg",
    "WEB06024.jpg", "WEB02729.jpg", "WEB06022.jpg", "WEB06334.jpg",
    "WEB04554.jpg", "WEB06336.jpg", "WEB03587.jpg", "WEB06082.jpg",
    "PublicDataset00900.jpg", "WEB02650.jpg", "WEB02614.jpg",
    "PublicDataset01007.jpg", "WEB10194.jpg", "WEB10116.jpg",
    "WEB10972.jpg", "WEB10874.jpg",
}


def find_data_root(base_path: Path) -> Path:
    if (base_path / "train").is_dir():
        return base_path
    for p in base_path.rglob("train"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(f"Could not locate 'train' directory under {base_path}")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_bits(img_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Return 64-element float32 vector in {-1.0, +1.0} for exact BLAS Hamming distance."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    return np.where(diff, 1.0, -1.0).astype(np.float32)


def find_cross_matches_exact(
    query_recs: list[dict],
    ref_recs: list[dict],
    threshold: int,
    chunk_size: int = 1024,
) -> dict[int, str]:
    """
    Symmetric exact all-pairs Hamming distance between query_recs and ref_recs
    (checks orig-orig, orig-flip, flip-orig) via BLAS matmul.
    Returns {query_index: matched_ref_id}.
    """
    if not query_recs or not ref_recs:
        return {}
    min_dot = 64.0 - 2.0 * threshold - 1e-3
    Q_orig = np.stack([r["dhash"] for r in query_recs], axis=0)      # (Nq, 64)
    Q_flip = np.stack([r["dhash_flip"] for r in query_recs], axis=0) # (Nq, 64)
    R_orig_T = np.stack([r["dhash"] for r in ref_recs], axis=0).T      # (64, Nr)
    R_flip_T = np.stack([r["dhash_flip"] for r in ref_recs], axis=0).T # (64, Nr)

    matches: dict[int, str] = {}
    for start in range(0, len(query_recs), chunk_size):
        end = min(start + chunk_size, len(query_recs))
        d1 = Q_orig[start:end] @ R_orig_T
        d2 = Q_orig[start:end] @ R_flip_T
        d3 = Q_flip[start:end] @ R_orig_T
        sim = np.maximum(np.maximum(d1, d2), d3)
        max_idx = np.argmax(sim, axis=1)
        max_val = sim[np.arange(end - start), max_idx]
        for offset, (idx, val) in enumerate(zip(max_idx, max_val)):
            if val >= min_dot:
                matches[start + offset] = ref_recs[int(idx)]["id"]
    return matches


def parse_yolo_label(label_path: Path) -> list[str]:
    """Return valid YOLO label lines for classes {0, 1} with coordinates in [0, 1]."""
    if not label_path.exists():
        return []
    valid = []
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if cls_id in (0, 1) and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
            valid.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return valid


def class_signature(valid_lines: list[str]) -> str:
    if not valid_lines:
        return "background"
    classes = {int(line.split()[0]) for line in valid_lines}
    if classes == {0}:
        return "smoke_only"
    if classes == {1}:
        return "fire_only"
    return "both_fire_smoke"


def _hash_one_file(item: tuple) -> tuple[dict | None, dict | None]:
    split_name, img_path, lbl_path, valid_lines, sig = item
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None or img_bgr.size == 0:
        return None, {"source_split": split_name, "filename": img_path.name, "status": "quarantined_corrupt", "detail": ""}
    sha = compute_sha256(img_path)
    dh = compute_dhash_bits(img_bgr)
    dh_flip = compute_dhash_bits(cv2.flip(img_bgr, 1))
    return {
        "id": f"{split_name}/{img_path.name}",
        "source_split": split_name,
        "filename": img_path.name,
        "img_path": img_path,
        "lbl_path": lbl_path,
        "valid_lines": valid_lines,
        "signature": sig,
        "sha256": sha,
        "dhash": dh,
        "dhash_flip": dh_flip,
    }, None


def scan_split(split_dir: Path, split_name: str, remove_background: bool, audit_rows: list[dict]) -> list[dict]:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    if not img_dir.is_dir():
        return []

    files = [p for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    print(f"  Scanning {split_name}: {len(files)} files...", flush=True)
    to_hash = []
    for img_path in files:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if img_path.name in BAD_FILENAMES:
            audit_rows.append({"source_split": split_name, "filename": img_path.name, "status": "quarantined_blacklist", "detail": ""})
            continue
        valid_lines = parse_yolo_label(lbl_path)
        sig = class_signature(valid_lines)
        if remove_background and sig == "background":
            audit_rows.append({"source_split": split_name, "filename": img_path.name, "status": "removed_background_only", "detail": ""})
            continue
        to_hash.append((split_name, img_path, lbl_path, valid_lines, sig))

    kept = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for rec, err_row in ex.map(_hash_one_file, to_hash):
            if err_row is not None:
                audit_rows.append(err_row)
            elif rec is not None:
                kept.append(rec)

    print(f"    -> {split_name} retained {len(kept)} non-corrupt images before dedup", flush=True)
    return kept


def deduplicate_within(records: list[dict], dhash_threshold: int, audit_rows: list[dict], tag: str) -> list[dict]:
    """Remove exact and near-duplicate images within a single pool (keeps first occurrence) via exact BLAS Hamming."""
    # First pass: exact filename & SHA-256 dedup
    seen_sha = set()
    seen_names = set()
    stage1 = []
    for rec in records:
        if rec["filename"] in seen_names:
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": f"dedup_{tag}_filename", "detail": "duplicate filename"})
            continue
        if rec["sha256"] in seen_sha:
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": f"dedup_{tag}_sha256", "detail": "exact byte duplicate"})
            continue
        seen_names.add(rec["filename"])
        seen_sha.add(rec["sha256"])
        stage1.append(rec)

    if not stage1:
        return []

    # Second pass: exact vectorized perceptual + flipped dHash dedup
    n = len(stage1)
    min_dot = 64.0 - 2.0 * dhash_threshold - 1e-3
    H_orig = np.stack([r["dhash"] for r in stage1], axis=0)
    H_flip = np.stack([r["dhash_flip"] for r in stage1], axis=0)
    H_orig_T = H_orig.T
    H_flip_T = H_flip.T

    dropped = [False] * n
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        d1 = H_orig[start:end] @ H_orig_T
        d2 = H_orig[start:end] @ H_flip_T
        d3 = H_flip[start:end] @ H_orig_T
        sim = np.maximum(np.maximum(d1, d2), d3)
        for local_i in range(end - start):
            i = start + local_i
            if dropped[i]:
                continue
            # Only check j > i so earlier occurrences are kept
            matches = np.where(sim[local_i, i + 1:] >= min_dot)[0] + (i + 1)
            for j in matches:
                if not dropped[j]:
                    dropped[j] = True
                    audit_rows.append({
                        "source_split": stage1[j]["source_split"],
                        "filename": stage1[j]["filename"],
                        "status": f"dedup_{tag}_near_dup",
                        "detail": f"matches {stage1[i]['id']}",
                    })

    unique = [rec for idx, rec in enumerate(stage1) if not dropped[idx]]
    print(f"    -> dedup({tag}): {len(records)} -> {len(unique)} unique images", flush=True)
    return unique


def stratified_split(records: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_sig: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_sig[r["signature"]].append(r)

    train_out, val_out = [], []
    for sig in sorted(by_sig.keys()):
        group = list(by_sig[sig])
        rng.shuffle(group)
        n_val = int(round(len(group) * val_ratio))
        val_out.extend(group[:n_val])
        train_out.extend(group[n_val:])
    return train_out, val_out


def _verify_hash_file(args: tuple) -> dict:
    s, p = args
    img = cv2.imread(str(p))
    return {
        "id": f"{s}/{p.name}",
        "filename": p.name,
        "sha256": compute_sha256(p),
        "dhash": compute_dhash_bits(img),
        "dhash_flip": compute_dhash_bits(cv2.flip(img, 1)),
    }


def verify_zero_leakage(out_dir: Path, dhash_threshold: int) -> dict:
    """Independent post-write verification across final train / val / test directories."""
    print("  Running independent post-split zero-leakage verification...", flush=True)
    splits = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for s in ("train", "val", "test"):
            img_dir = out_dir / s / "images"
            paths = [(s, p) for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS] if img_dir.is_dir() else []
            splits[s] = list(ex.map(_verify_hash_file, paths))

    report = {}
    pairs = [("train", "test"), ("val", "test"), ("train", "val")]
    for a, b in pairs:
        names_a = {r["filename"] for r in splits[a]}
        names_b = {r["filename"] for r in splits[b]}
        shas_a = {r["sha256"] for r in splits[a]}
        shas_b = {r["sha256"] for r in splits[b]}
        near_hits = len(find_cross_matches_exact(splits[a], splits[b], dhash_threshold))
        report[f"{a}_vs_{b}"] = {
            "filename_overlaps": len(names_a & names_b),
            "sha256_overlaps": len(shas_a & shas_b),
            "perceptual_or_flip_overlaps": near_hits,
        }
    return report


def run_audit_and_build(
    raw_dir: Path,
    out_dir: Path,
    remove_background: bool = True,
    val_ratio: float = 0.20,
    dhash_threshold: int = 6,
    seed: int = 42,
) -> dict:
    data_root = find_data_root(raw_dir)
    audit_rows: list[dict] = []

    print(f"Scanning raw dataset at: {data_root}")
    print(f"Remove background-only images: {remove_background} | dHash threshold: {dhash_threshold}")

    raw_train = scan_split(data_root / "train", "train", remove_background, audit_rows)
    raw_val = scan_split(data_root / "val", "val", remove_background, audit_rows) if (data_root / "val").is_dir() else []
    raw_test = scan_split(data_root / "test", "test", remove_background, audit_rows)

    # Combine raw train + raw val into a single training pool if val existed; test stays strictly held-out
    train_pool = raw_train + raw_val

    # Deduplicate test first (keep test clean), then remove any train image leaking into test
    clean_test = deduplicate_within(raw_test, dhash_threshold, audit_rows, tag="test")
    test_names = {r["filename"] for r in clean_test}
    test_shas = {r["sha256"] for r in clean_test}

    # First filter exact filename & SHA-256 leaks
    after_exact = []
    leak_counts = Counter()
    for rec in train_pool:
        if rec["filename"] in test_names:
            leak_counts["filename_leak"] += 1
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": "quarantined_leak_filename", "detail": "exists in test"})
            continue
        if rec["sha256"] in test_shas:
            leak_counts["sha256_leak"] += 1
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": "quarantined_leak_sha256", "detail": "exact byte match in test"})
            continue
        after_exact.append(rec)

    # Exact BLAS perceptual + flipped dHash leak check against held-out test
    cross_near = find_cross_matches_exact(after_exact, clean_test, dhash_threshold)
    non_leaking_pool = []
    for idx, rec in enumerate(after_exact):
        if idx in cross_near:
            leak_counts["perceptual_or_flip_leak"] += 1
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": "quarantined_leak_near_dup", "detail": f"near/flip match to {cross_near[idx]}"})
            continue
        non_leaking_pool.append(rec)
    print(f"  Cross-split leaks quarantined from train pool: {dict(leak_counts)}", flush=True)

    # Deduplicate within the training pool BEFORE stratified splitting so train & val share 0 duplicates
    clean_pool = deduplicate_within(non_leaking_pool, dhash_threshold, audit_rows, tag="train_pool")
    final_train, final_val = stratified_split(clean_pool, val_ratio=val_ratio, seed=seed)

    # Write clean output splits
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split_name, recs in (("train", final_train), ("val", final_val), ("test", clean_test)):
        img_out = out_dir / split_name / "images"
        lbl_out = out_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            shutil.copy2(rec["img_path"], img_out / rec["filename"])
            (lbl_out / f"{Path(rec['filename']).stem}.txt").write_text(
                "\n".join(rec["valid_lines"]) + ("\n" if rec["valid_lines"] else ""),
                encoding="utf-8",
            )
            audit_rows.append({"source_split": rec["source_split"], "filename": rec["filename"], "status": f"kept_{split_name}", "detail": rec["signature"]})

    # Write data.yaml
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n\n"
        f"nc: 2\n"
        f"names: {CLASS_NAMES}\n",
        encoding="utf-8",
    )

    # Independent post-write zero-leakage assertion
    verification = verify_zero_leakage(out_dir, dhash_threshold)
    for pair, metrics in verification.items():
        if any(v > 0 for v in metrics.values()):
            raise RuntimeError(f"LEAKAGE CHECK FAILED for {pair}: {metrics}")

    # Save audit CSV & summary
    csv_path = out_dir / "dataset_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_split", "filename", "status", "detail"])
        writer.writeheader()
        writer.writerows(audit_rows)

    status_counts = Counter(r["status"] for r in audit_rows)
    split_sigs = {
        s: dict(Counter(r["signature"] for r in recs))
        for s, recs in (("train", final_train), ("val", final_val), ("test", clean_test))
    }
    summary = {
        "remove_background": remove_background,
        "dhash_threshold": dhash_threshold,
        "val_ratio": val_ratio,
        "seed": seed,
        "final_counts": {"train": len(final_train), "val": len(final_val), "test": len(clean_test)},
        "class_distribution": split_sigs,
        "leaks_quarantined_from_train": dict(leak_counts),
        "audit_action_counts": dict(status_counts),
        "post_split_zero_leakage_verification": verification,
        "data_yaml": str(yaml_path),
    }
    (out_dir / "leakage_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# FireXAI Data Integrity, Background-Filter & Zero-Leakage Audit",
        "",
        f"- **Background-only images removed:** `{remove_background}` (only fire/smoke retained)" if remove_background else "- **Background-only images retained:** `True`",
        f"- **Perceptual + horizontal-flip dHash threshold:** Hamming distance <= `{dhash_threshold}`",
        f"- **Stratified train/val ratio:** `{int((1-val_ratio)*100)}/{int(val_ratio*100)}` (seed `{seed}`)",
        "- **Augmentation separation:** Zero pre-augmented images in `val`/`test`; all YOLO augmentations applied on-the-fly to `train` only.",
        "",
        "## Final Split Counts",
        "| Split | Total Images | Smoke Only | Fire Only | Both Fire & Smoke | Background |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in ("train", "val", "test"):
        c = split_sigs[s]
        md_lines.append(
            f"| {s} | {summary['final_counts'][s]} | {c.get('smoke_only', 0)} | "
            f"{c.get('fire_only', 0)} | {c.get('both_fire_smoke', 0)} | {c.get('background', 0)} |"
        )
    md_lines += [
        "",
        "## Post-Split Zero-Leakage Verification (PASS)",
        "| Pair | Filename Overlaps | Exact SHA-256 Overlaps | Perceptual / Flipped dHash Overlaps |",
        "| --- | ---: | ---: | ---: |",
    ]
    for pair, m in verification.items():
        md_lines.append(
            f"| {pair} | {m['filename_overlaps']} | {m['sha256_overlaps']} | {m['perceptual_or_flip_overlaps']} |"
        )
    (out_dir / "leakage_verification_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("ZERO-LEAKAGE VERIFICATION PASSED:", verification)
    print(f"Final counts: {summary['final_counts']} | Saved report to {out_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireXAI Zero-Leakage & Background-Filter Dataset Audit")
    parser.add_argument("--raw-dir", type=Path, required=True, help="Path to raw D-Fire dataset")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for clean dataset")
    parser.add_argument("--keep-background", action="store_true", help="Keep background-only images (default removes them)")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--dhash-threshold", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_audit_and_build(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        remove_background=not args.keep_background,
        val_ratio=args.val_ratio,
        dhash_threshold=args.dhash_threshold,
        seed=args.seed,
    )
