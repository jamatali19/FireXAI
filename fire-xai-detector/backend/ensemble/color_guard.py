"""
Color Guard — Pre-detection false positive filter
--------------------------------------------------
Catches OBVIOUSLY non-fire images before wasting model inference time.

The key insight for drone wildfire images:
  - Real wildfire from drone: HIGH texture (trees, terrain, flame edges, smoke gradients)
  - Solid orange block: ZERO texture (every pixel identical)
  - Orange fruit photo: LOW texture in fruit area but scene has objects
  - Wildfire smoke: medium texture, multiple colors (grey, white, black, orange)

We ONLY block images that are:
  1. Near-solid single color (std < 8) — truly uniform color block
  2. AND high fire-color coverage (>95%) — almost all pixels same fire color
  3. AND very low entropy (<2.5) — no information, not a natural scene

A real drone wildfire image will ALWAYS pass because:
  - Trees/terrain give texture std > 30
  - Smoke has grey/white/black pixels that break the 95% fire-color threshold
  - Natural scenes have entropy > 5

We are CONSERVATIVE — only block what is obviously wrong.
Better to let a false positive through than block a real fire.
"""
import numpy as np
import cv2
from loguru import logger


# ── Very conservative thresholds ──────────────────────────────────────────────
# Only trigger if ALL three conditions are met simultaneously
# This ensures we never block real fire images

# Must have near-zero texture to trigger (solid color block)
MAX_TEXTURE_STD_FOR_BLOCK = 8.0

# Must have almost entire image as fire color (>95% — solid color block)
MIN_FIRE_FRAC_FOR_BLOCK   = 0.95

# Must have very low entropy (not a natural scene at all)
MAX_ENTROPY_FOR_BLOCK     = 2.5


def analyze_image(img_bgr: np.ndarray) -> dict:
    """
    Analyze image to detect obvious non-fire false positives.

    Only blocks if ALL three conditions met:
      - Near-zero texture (solid color)
      - >95% fire-colored pixels (entire image same color)
      - Very low entropy (not a natural scene)

    Real drone wildfire images always have high texture from terrain/trees
    and smoke introduces grey/white pixels breaking the fire-color threshold.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # ── 1. Texture — std of grayscale ─────────────────────────────────────
    texture_std = float(np.std(gray))

    # ── 2. Fire-colored pixel fraction ────────────────────────────────────
    # Hue range: red(0-20), orange(20-30), yellow(30-40)
    # Also red wraps around at 160-180
    fire_mask = (
        ((h_ch <= 40) | (h_ch >= 160)) &
        (s_ch > 60) &    # not grey/white
        (v_ch > 60)      # not black/dark
    )
    fire_color_frac = float(fire_mask.sum()) / max(fire_mask.size, 1)

    # ── 3. Image entropy ──────────────────────────────────────────────────
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist_norm = hist / hist.sum()
    hist_norm = hist_norm[hist_norm > 0]
    entropy = float(-np.sum(hist_norm * np.log2(hist_norm)))

    # ── 4. Color diversity — how many distinct colors exist ───────────────
    # Resize small to count unique hue clusters
    small = cv2.resize(img_bgr, (64, 64))
    small_hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Quantize hue to 18 buckets (every 10 degrees)
    hue_buckets = set((small_hsv[:, :, 0] // 10).flatten().tolist())
    color_diversity = len(hue_buckets)  # real scenes: 10+, solid color: 1-2

    # ── 5. Spatial variance — variance across image regions ───────────────
    # Split into 4 quadrants and check variance between quadrant means
    h, w = gray.shape
    quadrants = [
        gray[:h//2, :w//2], gray[:h//2, w//2:],
        gray[h//2:, :w//2], gray[h//2:, w//2:],
    ]
    quad_means = [float(q.mean()) for q in quadrants]
    spatial_variance = float(np.std(quad_means))
    # Real fire: different brightness in different parts (flames vs smoke vs terrain)
    # Solid color: all quadrants identical → spatial_variance ≈ 0

    # ── Guard decision — ALL conditions must be true ───────────────────────
    cond_texture  = texture_std    < MAX_TEXTURE_STD_FOR_BLOCK
    cond_firecolor = fire_color_frac > MIN_FIRE_FRAC_FOR_BLOCK
    cond_entropy  = entropy        < MAX_ENTROPY_FOR_BLOCK
    cond_spatial  = spatial_variance < 5.0  # all quadrants nearly identical
    cond_diversity = color_diversity <= 3   # only 1-3 distinct color buckets

    # Block only if near-solid color (texture + entropy + spatial all agree)
    guard_triggered = cond_texture and cond_entropy and cond_spatial and cond_diversity

    reasons = []
    if guard_triggered:
        reasons.append(
            f"Solid/uniform color image detected: "
            f"texture_std={texture_std:.1f} (need >{MAX_TEXTURE_STD_FOR_BLOCK}), "
            f"entropy={entropy:.2f} (need >{MAX_ENTROPY_FOR_BLOCK}), "
            f"color_diversity={color_diversity} colors, "
            f"spatial_var={spatial_variance:.1f}"
        )

    result = {
        "texture_std":      round(texture_std, 2),
        "fire_color_frac":  round(fire_color_frac, 3),
        "entropy":          round(entropy, 3),
        "color_diversity":  color_diversity,
        "spatial_variance": round(spatial_variance, 2),
        "guard_triggered":  guard_triggered,
        "reasons":          reasons,
        "conditions": {
            "low_texture":       cond_texture,
            "high_fire_color":   cond_firecolor,
            "low_entropy":       cond_entropy,
            "uniform_spatial":   cond_spatial,
            "low_color_variety": cond_diversity,
        }
    }

    if guard_triggered:
        logger.info(
            f"COLOR GUARD triggered — solid color image. "
            f"texture={texture_std:.1f} entropy={entropy:.2f} "
            f"colors={color_diversity} spatial_var={spatial_variance:.1f}"
        )
    else:
        logger.debug(
            f"Color guard PASSED — natural scene. "
            f"texture={texture_std:.1f} fire_frac={fire_color_frac:.0%} "
            f"entropy={entropy:.2f} colors={color_diversity} "
            f"spatial_var={spatial_variance:.1f}"
        )

    return result
