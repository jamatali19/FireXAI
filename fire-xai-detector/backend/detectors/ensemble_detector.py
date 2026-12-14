"""
Ensemble Detector — 6 model slots
Runs all loaded fire/smoke models and feeds into EnsembleVoter.
Context model runs separately and feeds into RiskEngine.
"""
import time
import numpy as np
from loguru import logger

from config import settings
from detectors.fire_detector import FireSmokeDetector
from detectors.context_detector import ContextDetector
from ensemble.vote import EnsembleVoter, ModelInput, EnsembleResult


class EnsembleDetector:

    def __init__(self, registry):
        self.registry = registry
        self.voter    = EnsembleVoter()

        # Wrap each loaded model
        self._combined     = FireSmokeDetector(registry.combined_model)
        self._context      = ContextDetector(registry.context_model)
        self._fire_only    = FireSmokeDetector(registry.fire_only_model)   if registry.fire_only_model   else None
        self._smoke_only   = FireSmokeDetector(registry.smoke_only_model)  if registry.smoke_only_model  else None
        self._extra1       = FireSmokeDetector(registry.extra_model_1)     if registry.extra_model_1     else None
        self._extra2       = FireSmokeDetector(registry.extra_model_2)     if registry.extra_model_2     else None

        logger.info(
            f"EnsembleDetector: "
            f"combined={'✓' if registry.combined_model else '✗'} | "
            f"fire_only={'✓' if registry.fire_only_model else '✗'} | "
            f"smoke_only={'✓' if registry.smoke_only_model else '✗'} | "
            f"extra1={'✓' if registry.extra_model_1 else '✗'} | "
            f"extra2={'✓' if registry.extra_model_2 else '✗'} | "
            f"context={'✓' if registry.context_model else '✗'}"
        )

    def _run(self, detector: FireSmokeDetector, img: np.ndarray, conf: float, name: str, weight: float) -> ModelInput:
        """Run one detector and wrap result as ModelInput for voting."""
        result = detector.predict(img, conf=conf)
        dets   = [d.to_dict() for d in result.detections]
        logger.debug(f"  [{name}] {len(dets)} detections at conf≥{conf:.2f}")
        return ModelInput(name=name, detections=dets, weight=weight, active=True)

    def predict(self, img: np.ndarray, fire_conf: float = None, context_conf: float = None):
        fc = fire_conf    if fire_conf    is not None else settings.FIRE_CONFIDENCE
        cc = context_conf if context_conf is not None else settings.CONTEXT_CONFIDENCE

        t0 = time.perf_counter()

        # Context runs independently — not part of the vote
        context_result = self._context.predict(img, conf=cc)

        # Build voter inputs — only add slots that are loaded
        inputs: list[ModelInput] = []

        if self.registry.combined_model:
            inputs.append(self._run(self._combined, img, fc, "combined_fire_smoke", settings.COMBINED_MODEL_WEIGHT))

        if self._fire_only and self.registry.fire_only_model:
            inputs.append(self._run(self._fire_only, img, fc, settings.FIRE_ONLY_MODEL_NAME, settings.FIRE_ONLY_MODEL_WEIGHT))

        if self._smoke_only and self.registry.smoke_only_model:
            inputs.append(self._run(self._smoke_only, img, fc, settings.SMOKE_ONLY_MODEL_NAME, settings.SMOKE_ONLY_MODEL_WEIGHT))

        if self._extra1 and self.registry.extra_model_1:
            inputs.append(self._run(self._extra1, img, fc, settings.EXTRA_MODEL_1_NAME, settings.EXTRA_MODEL_1_WEIGHT))

        if self._extra2 and self.registry.extra_model_2:
            inputs.append(self._run(self._extra2, img, fc, settings.EXTRA_MODEL_2_NAME, settings.EXTRA_MODEL_2_WEIGHT))

        ensemble_result = self.voter.vote(inputs)

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            f"Ensemble [{len(inputs)} voters | {elapsed:.0f}ms]: "
            f"verdict={ensemble_result.verdict} | "
            f"fire={ensemble_result.has_fire} | "
            f"smoke={ensemble_result.has_smoke} | "
            f"cross_confirmed={ensemble_result.cross_confirmed} | "
            f"conf={ensemble_result.ensemble_conf:.2f}"
        )

        return ensemble_result, context_result
