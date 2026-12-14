"""
Fire / Smoke Detector — YOLOv8 Model 1
"""
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from loguru import logger

from config import settings


@dataclass
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "fire_model"

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
            "source": self.source,
        }


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    model_name: str = "fire_smoke"
    image_shape: tuple = (0, 0)
    inference_ms: float = 0.0

    @property
    def has_fire(self) -> bool:
        return any(d.label.lower() == "fire" for d in self.detections)

    @property
    def has_smoke(self) -> bool:
        return any(d.label.lower() == "smoke" for d in self.detections)

    @property
    def max_confidence(self) -> float:
        return max((d.confidence for d in self.detections), default=0.0)

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "image_shape": self.image_shape,
            "inference_ms": round(self.inference_ms, 2),
            "has_fire": self.has_fire,
            "has_smoke": self.has_smoke,
            "max_confidence": self.max_confidence,
            "detections": [d.to_dict() for d in self.detections],
        }


class FireSmokeDetector:
    def __init__(self, model):
        self.model = model

    def predict(self, img: np.ndarray, conf: float = None) -> DetectionResult:
        """
        conf: confidence threshold (overrides .env if provided)
        """
        if self.model is None:
            logger.error("Fire model not loaded.")
            return DetectionResult()

        threshold = conf if conf is not None else settings.FIRE_CONFIDENCE

        t0 = time.perf_counter()
        results = self.model.predict(
            img,
            conf=threshold,
            iou=settings.IOU_THRESHOLD,
            verbose=False,
        )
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
                    source="fire_model",
                ))

        return DetectionResult(
            detections=detections,
            model_name="fire_smoke",
            image_shape=img.shape[:2],
            inference_ms=elapsed,
        )
