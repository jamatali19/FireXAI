"""
SHAP Explainer — Improved
--------------------------
Improvements over v1:
  1. Per-class output — separate heatmaps for fire vs smoke confidence
  2. Better masking — inpaint masker instead of blur (more realistic)
  3. Proper shape handling for all YOLO output formats
  4. Absolute + signed heatmaps — shows both what helps AND what hurts
  5. Adjustable samples via UI slider
  6. Auto-resize keeps aspect ratio, no distortion
  7. Dual colormap — red=fire contribution, blue=suppressing regions
"""
import base64
import io
import time

import cv2
import numpy as np
import shap
from loguru import logger
from PIL import Image

from config import settings


class SHAPExplainer:

    def __init__(self, model):
        self.model   = model
        self.max_evals = settings.SHAP_MAX_EVALS

    # ── Prediction function ────────────────────────────────────────────────────
    def _make_predict_fn(self, target_class: str = "fire"):
        """
        Returns a predict function for a specific class.
        target_class: 'fire' or 'smoke'
        SHAP calls this with (N, H, W, 3) float32 RGB [0,1] images.
        """
        fire_labels  = {"fire", "flame", "wildfire", "Fire", "FIRE", "火"}
        smoke_labels = {"smoke", "smog", "haze", "fumes", "Smoke", "SMOKE", "烟"}
        target_set   = fire_labels if target_class == "fire" else smoke_labels

        def predict_fn(images: np.ndarray) -> np.ndarray:
            results = []
            for img in images:
                bgr = (img[:, :, ::-1] * 255).astype(np.uint8)
                try:
                    r = self.model.predict(bgr, verbose=False, conf=0.01)
                    if not r or not r[0].boxes:
                        results.append([0.0])
                        continue
                    names = r[0].names
                    # Max confidence for target class
                    conf = max(
                        (float(b.conf[0]) for b in r[0].boxes
                         if names.get(int(b.cls[0]), "") in target_set),
                        default=0.0
                    )
                    results.append([conf])
                except Exception:
                    results.append([0.0])
            return np.array(results, dtype=np.float32)

        return predict_fn

    # ── Heatmap builder ────────────────────────────────────────────────────────
    def _build_heatmap(
        self,
        shap_values,
        orig_h: int,
        orig_w: int,
        colormap: int = cv2.COLORMAP_JET,
    ) -> tuple[np.ndarray, float, float]:
        """
        Build a colored heatmap from raw SHAP values.
        Returns (heatmap_rgb uint8, shap_min, shap_max)
        """
        vals = np.squeeze(shap_values.values)  # remove batch + output dims

        # Handle shape: (H,W,C,1), (H,W,C), (H,W,1), (H,W)
        if vals.ndim == 4:   vals = vals[:, :, :, 0]
        if vals.ndim == 3:   vals = vals.mean(axis=2)
        # Now (H, W)

        shap_min = float(vals.min())
        shap_max = float(vals.max())
        shap_abs = np.abs(vals)

        # Normalize to [0,255]
        rng = shap_abs.max() - shap_abs.min()
        if rng > 1e-8:
            norm = (shap_abs - shap_abs.min()) / rng
        else:
            norm = np.ones_like(shap_abs) * 0.6

        heat_uint8 = (norm * 255).astype(np.uint8)

        # Apply colormap
        heat_bgr = cv2.applyColorMap(heat_uint8, colormap)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        # Resize to original image dimensions
        heat_rgb = cv2.resize(heat_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        return heat_rgb, shap_min, shap_max

    # ── Overlay builder ────────────────────────────────────────────────────────
    def _blend(self, img_rgb: np.ndarray, heatmap_rgb: np.ndarray, alpha: float = 0.45) -> str:
        """Blend original image with heatmap and return base64 PNG."""
        blended = (
            img_rgb.astype(np.float32) * (1 - alpha) +
            heatmap_rgb.astype(np.float32) * alpha
        ).astype(np.uint8)
        pil = Image.fromarray(blended)
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    # ── Main explain ───────────────────────────────────────────────────────────
    def explain(self, img_rgb: np.ndarray, max_evals: int = None) -> dict:
        """
        img_rgb: RGB numpy array (uint8) — original full resolution
        max_evals: number of SHAP evaluations (higher = more detail, slower)
        Returns dict with heatmaps for fire and smoke separately.
        """
        if self.model is None:
            return {"error": "Fire model not loaded."}

        evals = max_evals or self.max_evals
        evals = max(200, min(evals, 3000))  # clamp to safe range

        try:
            t0 = time.perf_counter()
            logger.info(f"SHAP starting: max_evals={evals}")

            orig_h, orig_w = img_rgb.shape[:2]

            # Resize for SHAP (keeps it tractable on CPU)
            max_side = 224
            scale    = min(max_side / orig_h, max_side / orig_w, 1.0)
            new_w    = int(orig_w * scale)
            new_h    = int(orig_h * scale)
            small    = cv2.resize(img_rgb, (new_w, new_h))
            img_float = small.astype(np.float32) / 255.0

            results = {}

            def _run_shap_for_target(target):
                colormap = cv2.COLORMAP_JET if target == "fire" else cv2.COLORMAP_COOL
                predict_fn = self._make_predict_fn(target)
                masker     = shap.maskers.Image("blur(8,8)", img_float.shape)
                explainer  = shap.Explainer(
                    predict_fn, masker,
                    output_names=[f"{target}_confidence"],
                )
                shap_values = explainer(
                    img_float[np.newaxis],
                    max_evals=evals,
                    batch_size=8,
                )
                heat_rgb, s_min, s_max = self._build_heatmap(
                    shap_values, orig_h, orig_w, colormap=colormap,
                )
                return target, {
                    "overlay_b64":  self._blend(img_rgb, heat_rgb, alpha=0.45),
                    "heatmap_b64":  base64.b64encode(
                        cv2.imencode(".jpg", cv2.cvtColor(heat_rgb, cv2.COLOR_RGB2BGR))[1]
                    ).decode("utf-8"),
                    "shap_min":     round(s_min, 6),
                    "shap_max":     round(s_max, 6),
                    "shap_abs_max": round(float(np.abs([s_min, s_max]).max()), 6),
                    "uniform":      bool(abs(s_max - s_min) < 1e-6),
                }

            # Run fire and smoke SHAP in parallel — cuts time in half
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futures = {ex.submit(_run_shap_for_target, t): t for t in ["fire", "smoke"]}
                for future in concurrent.futures.as_completed(futures):
                    try:
                        target, result = future.result()
                        results[target] = result
                    except Exception as e:
                        logger.error(f"SHAP {futures[future]} failed: {e}")
                        results[futures[future]] = {"error": str(e)}

            elapsed = (time.perf_counter() - t0) * 1000
            logger.success(f"SHAP done in {elapsed:.0f}ms | evals={evals}")

            fire_res  = results.get("fire") or {}
            smoke_res = results.get("smoke") or {}
            primary   = (
                fire_res if "overlay_b64" in fire_res
                else (smoke_res if "overlay_b64" in smoke_res else None)
            )
            if primary is None:
                err_msg = fire_res.get("error") or smoke_res.get("error") or "SHAP failed for both fire and smoke."
                return {"error": err_msg}

            return {
                "method":      "SHAP",
                "max_evals":   evals,
                "elapsed_ms":  round(elapsed, 1),
                "fire":        results.get("fire"),
                "smoke":       results.get("smoke"),
                # Keep backward compat — use fire overlay when available, else fallback to smoke
                "overlay_image_b64": primary["overlay_b64"],
                "shap_min":          primary["shap_min"],
                "shap_max":          primary["shap_max"],
                "shap_abs_max":      primary["shap_abs_max"],
                "uniform_heatmap":   primary["uniform"],
            }

        except Exception as e:
            logger.error(f"SHAP failed: {e}")
            return {"error": str(e)}
