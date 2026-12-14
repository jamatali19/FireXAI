"""
Model Registry — 6 model slots
Slot 1: combined fire+smoke     (required)
Slot 2: context/general objects (optional)
Slot 3: fire specialist         (optional)
Slot 4: smoke specialist        (optional)
Slot 5: extra model 1           (optional)
Slot 6: extra model 2           (optional)
"""
import functools
import torch
from pathlib import Path
from typing import Optional
from loguru import logger
from ultralytics import YOLO
from config import settings

# PyTorch 2.6 fix
_orig_load = torch.load
@functools.wraps(_orig_load)
def _safe_load(f, *args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_load(f, *args, **kwargs)
torch.load = _safe_load


class ModelRegistry:

    def __init__(self):
        self._combined_model:    Optional[YOLO] = None
        self._context_model:     Optional[YOLO] = None
        self._fire_only_model:   Optional[YOLO] = None
        self._smoke_only_model:  Optional[YOLO] = None
        self._extra_model_1:     Optional[YOLO] = None
        self._extra_model_2:     Optional[YOLO] = None
        self.device = settings.resolved_device

    def load_all(self):
        logger.info(f"Device: {self.device.upper()}")
        logger.info("Loading models...")

        self._combined_model   = self._load(settings.FIRE_MODEL_PATH,      "Slot 1 — Combined fire+smoke")
        self._context_model    = self._load(settings.CONTEXT_MODEL_PATH,    "Slot 2 — Context/general") if settings.context_model_exists   else None
        self._fire_only_model  = self._load(settings.FIRE_ONLY_MODEL_PATH,  f"Slot 3 — {settings.FIRE_ONLY_MODEL_NAME}") if settings.fire_only_model_exists  else None
        self._smoke_only_model = self._load(settings.SMOKE_ONLY_MODEL_PATH, f"Slot 4 — {settings.SMOKE_ONLY_MODEL_NAME}") if settings.smoke_only_model_exists else None
        self._extra_model_1    = self._load(settings.EXTRA_MODEL_1_PATH,    f"Slot 5 — {settings.EXTRA_MODEL_1_NAME}") if settings.extra_model_1_exists    else None
        self._extra_model_2    = self._load(settings.EXTRA_MODEL_2_PATH,    f"Slot 6 — {settings.EXTRA_MODEL_2_NAME}") if settings.extra_model_2_exists    else None

        if not settings.context_model_exists:   logger.warning("Slot 2 (context) not configured.")
        if not settings.fire_only_model_exists:  logger.info("Slot 3 (fire specialist) not configured.")
        if not settings.smoke_only_model_exists: logger.info("Slot 4 (smoke specialist) not configured.")
        if not settings.extra_model_1_exists:    logger.info("Slot 5 (extra model 1) not configured.")
        if not settings.extra_model_2_exists:    logger.info("Slot 6 (extra model 2) not configured.")

        logger.success(f"Ensemble ready — {self.active_ensemble_count} fire/smoke voter(s) | context: {self._context_model is not None}")

    def _load(self, path: str, name: str) -> Optional[YOLO]:
        p = Path(path)
        if not p.exists():
            logger.error(f"  ✗ {name}: file not found at {path}")
            return None
        try:
            model = YOLO(str(p))
            model.to(self.device)
            logger.success(f"  ✓ {name}: {p.name}")
            return model
        except Exception as e:
            logger.error(f"  ✗ {name} failed: {e}")
            return None

    # ── Properties ────────────────────────────────────────────────────────
    @property
    def combined_model(self)    -> Optional[YOLO]: return self._combined_model
    @property
    def fire_model(self)        -> Optional[YOLO]: return self._combined_model   # backward compat
    @property
    def context_model(self)     -> Optional[YOLO]: return self._context_model
    @property
    def fire_only_model(self)   -> Optional[YOLO]: return self._fire_only_model
    @property
    def smoke_only_model(self)  -> Optional[YOLO]: return self._smoke_only_model
    @property
    def extra_model_1(self)     -> Optional[YOLO]: return self._extra_model_1
    @property
    def extra_model_2(self)     -> Optional[YOLO]: return self._extra_model_2

    @property
    def active_ensemble_count(self) -> int:
        return sum(m is not None for m in [
            self._combined_model,
            self._fire_only_model,
            self._smoke_only_model,
            self._extra_model_1,
            self._extra_model_2,
        ])

    def status(self) -> dict:
        return {
            "device":           self.device,
            "slot1_combined":   self._combined_model   is not None,
            "slot2_context":    self._context_model    is not None,
            "slot3_fire_only":  self._fire_only_model  is not None,
            "slot4_smoke_only": self._smoke_only_model is not None,
            "slot5_extra1":     self._extra_model_1    is not None,
            "slot6_extra2":     self._extra_model_2    is not None,
            "ensemble_voters":  self.active_ensemble_count,
        }


registry = ModelRegistry()
