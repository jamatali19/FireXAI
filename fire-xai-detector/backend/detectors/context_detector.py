"""
Context Detector — YOLOv8 Model 2
Detects environmental objects (tree, vehicle, building, wood etc.)
to assess fire spread risk.
"""
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

from config import settings
from detectors.fire_detector import Detection


CONTEXT_RISK_WEIGHTS: dict[str, float] = {
    "tree":      0.7,
    "wood":      0.9,
    "vehicle":   0.85,
    "car":       0.85,
    "truck":     0.9,
    "building":  0.8,
    "house":     0.8,
    "warehouse": 0.95,
    "gas_tank":  1.0,
    "person":    1.0,
    "default":   0.5,
}


@dataclass
class ContextResult:
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    enabled: bool = True

    @property
    def risk_objects(self) -> list[Detection]:
        return [
            d for d in self.detections
            if CONTEXT_RISK_WEIGHTS.get(d.label.lower(), CONTEXT_RISK_WEIGHTS["default"]) >= 0.7
        ]

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "inference_ms": round(self.inference_ms, 2),
            "detections": [d.to_dict() for d in self.detections],
            "risk_objects": [d.label for d in self.risk_objects],
        }


class ContextDetector:
    def __init__(self, model: Optional[object]):
        self.model = model
        self.enabled = model is not None

    def predict(self, img: np.ndarray, conf: float = None) -> ContextResult:
        if not self.enabled or self.model is None:
            return ContextResult(enabled=False)

        threshold = conf if conf is not None else settings.CONTEXT_CONFIDENCE

        t0 = time.perf_counter()
        results = self.model.predict(img, conf=threshold, iou=settings.IOU_THRESHOLD, verbose=False)
        elapsed = (time.perf_counter() - t0) * 1000

        detections = []
        for r in results:
            names = r.names
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label  = names.get(cls_id, str(cls_id))
                conf_v = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    label=label, confidence=conf_v,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    source="context_model",
                ))

        return ContextResult(detections=detections, inference_ms=elapsed)
