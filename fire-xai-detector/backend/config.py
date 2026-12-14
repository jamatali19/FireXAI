from pydantic_settings import BaseSettings
from pathlib import Path
import torch


class Settings(BaseSettings):
    # Device
    DEVICE: str = "auto"

    # ── Model paths — all 6 slots ──────────────────────────────────────────
    FIRE_MODEL_PATH:    str = "models/fire_smoke.pt"      # slot 1 — your original
    CONTEXT_MODEL_PATH: str = "models/context.pt"         # slot 2 — general objects
    FIRE_ONLY_MODEL_PATH:   str = ""                      # slot 3
    SMOKE_ONLY_MODEL_PATH:  str = ""                      # slot 4
    EXTRA_MODEL_1_PATH:     str = ""                      # slot 5
    EXTRA_MODEL_2_PATH:     str = ""                      # slot 6

    # ── Model names (shown in logs and UI) ────────────────────────────────
    FIRE_ONLY_MODEL_NAME:  str = "fire_specialist"
    SMOKE_ONLY_MODEL_NAME: str = "smoke_specialist"
    EXTRA_MODEL_1_NAME:    str = "extra_model_1"
    EXTRA_MODEL_2_NAME:    str = "extra_model_2"

    # ── Ensemble voting weights ────────────────────────────────────────────
    COMBINED_MODEL_WEIGHT:    float = 1.0
    FIRE_ONLY_MODEL_WEIGHT:   float = 1.1
    SMOKE_ONLY_MODEL_WEIGHT:  float = 1.1
    EXTRA_MODEL_1_WEIGHT:     float = 1.0
    EXTRA_MODEL_2_WEIGHT:     float = 1.0
    CONTEXT_MODEL_WEIGHT:     float = 0.6

    # ── Detection thresholds ───────────────────────────────────────────────
    FIRE_CONFIDENCE:    float = 0.30
    CONTEXT_CONFIDENCE: float = 0.30
    IOU_THRESHOLD:      float = 0.45

    # ── XAI ───────────────────────────────────────────────────────────────
    LIME_NUM_SAMPLES:  int = 150
    LIME_NUM_FEATURES: int = 10
    SHAP_MAX_EVALS:    int = 500

    # ── API ───────────────────────────────────────────────────────────────
    API_HOST:      str = "0.0.0.0"
    API_PORT:      int = 8000
    MAX_UPLOAD_MB: int = 20

    # ── Storage ───────────────────────────────────────────────────────────
    UPLOAD_DIR:  str = "uploads"
    RESULTS_DIR: str = "results"

    class Config:
        env_file = ".env"
        extra = "ignore"

    @property
    def resolved_device(self) -> str:
        if self.DEVICE == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.DEVICE

    def _exists(self, path: str) -> bool:
        return bool(path) and Path(path).exists()

    @property
    def fire_model_exists(self)        -> bool: return self._exists(self.FIRE_MODEL_PATH)
    @property
    def context_model_exists(self)     -> bool: return self._exists(self.CONTEXT_MODEL_PATH)
    @property
    def fire_only_model_exists(self)   -> bool: return self._exists(self.FIRE_ONLY_MODEL_PATH)
    @property
    def smoke_only_model_exists(self)  -> bool: return self._exists(self.SMOKE_ONLY_MODEL_PATH)
    @property
    def extra_model_1_exists(self)     -> bool: return self._exists(self.EXTRA_MODEL_1_PATH)
    @property
    def extra_model_2_exists(self)     -> bool: return self._exists(self.EXTRA_MODEL_2_PATH)


settings = Settings()
