"""
LIME Explainer
--------------
Explains WHY the fire/smoke model triggered on a given image.
Uses superpixel perturbation — shows which image regions caused the detection.

Output: base64-encoded overlay image + segment importance scores.
"""
import base64
import io
from typing import Optional

import numpy as np
from lime import lime_image
from loguru import logger
from PIL import Image
from skimage.segmentation import mark_boundaries

from config import settings


class LIMEExplainer:
    def __init__(self, model):
        self.model = model
        self.num_samples = settings.LIME_NUM_SAMPLES
        self.num_features = settings.LIME_NUM_FEATURES
        self.explainer = lime_image.LimeImageExplainer()

    def _predict_fn(self, images: np.ndarray) -> np.ndarray:
        """
        LIME calls this with perturbed image batches (RGB, float64).
        We return class probability arrays shape (N, num_classes).
        """
        results = []
        for img in images:
            # Convert RGB float → BGR uint8 for YOLO
            bgr = (img[:, :, ::-1] * 255).astype(np.uint8)
            r = self.model.predict(bgr, verbose=False, conf=0.01)

            # Build probability vector from detections
            if not r or not r[0].boxes:
                results.append([1.0, 0.0])  # no detection → zero hazard probability
                continue

            # Aggregate max confidence per class
            names = r[0].names
            class_scores: dict[int, float] = {}
            for box in r[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_scores[cls_id] = max(class_scores.get(cls_id, 0), conf)

            # We collapse to 2 classes: fire/smoke present vs not
            fire_score = max(class_scores.values(), default=0.0)
            results.append([1 - fire_score, fire_score])

        return np.array(results)

    def explain(self, img_rgb: np.ndarray, num_samples: Optional[int] = None) -> dict:
        """
        img_rgb: RGB numpy array (uint8)
        num_samples: optional per-request sample count (does not mutate shared instance)
        Returns dict with base64 overlay image and top segment scores.
        """
        if self.model is None:
            return {"error": "Fire model not available for LIME explanation."}

        samples = int(num_samples) if num_samples is not None else self.num_samples

        try:
            logger.info(f"Running LIME ({samples} samples)...")
            explanation = self.explainer.explain_instance(
                img_rgb.astype(np.float64) / 255.0,
                self._predict_fn,
                top_labels=1,
                hide_color=0,
                num_samples=samples,
            )

            top_label = explanation.top_labels[0]
            temp, mask = explanation.get_image_and_mask(
                top_label,
                positive_only=True,
                num_features=self.num_features,
                hide_rest=False,
            )

            # Build overlay image
            overlay = mark_boundaries(temp, mask, color=(1, 0, 0), mode="thick")
            overlay_uint8 = (overlay * 255).astype(np.uint8)
            pil_img = Image.fromarray(overlay_uint8)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            # Top segment importances
            local_exp = explanation.local_exp.get(top_label, [])
            segments = [
                {"segment_id": int(seg), "importance": round(float(score), 5)}
                for seg, score in sorted(local_exp, key=lambda x: abs(x[1]), reverse=True)[: self.num_features]
            ]

            return {
                "method": "LIME",
                "overlay_image_b64": b64,
                "top_label": int(top_label),
                "segments": segments,
                "num_samples": samples,
            }

        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return {"error": str(e)}
