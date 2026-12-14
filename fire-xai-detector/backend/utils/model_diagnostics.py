"""
Model Diagnostics
-----------------
Checks what class names each loaded model knows.
This tells you immediately why some models are not detecting fire/smoke —
they may be using different label names.
"""
from pathlib import Path
from loguru import logger
from config import settings


def _fname(path: str) -> str:
    return Path(path).name if path else "unconfigured"


def print_model_classes(registry):
    """Print class names for every loaded model at startup."""
    logger.info("=" * 60)
    logger.info("MODEL CLASS DIAGNOSTICS")
    logger.info("=" * 60)

    models = {
        f"Slot1 combined   ({_fname(settings.FIRE_MODEL_PATH)})":       registry.combined_model,
        f"Slot2 context    ({_fname(settings.CONTEXT_MODEL_PATH)})":    registry.context_model,
        f"Slot3 fire_only  ({_fname(settings.FIRE_ONLY_MODEL_PATH)})":  registry.fire_only_model,
        f"Slot4 smoke_only ({_fname(settings.SMOKE_ONLY_MODEL_PATH)})": registry.smoke_only_model,
        f"Slot5 extra1     ({_fname(settings.EXTRA_MODEL_1_PATH)})":    registry.extra_model_1,
        f"Slot6 extra2     ({_fname(settings.EXTRA_MODEL_2_PATH)})":    registry.extra_model_2,
    }

    fire_labels  = {"fire", "flame", "wildfire", "Fire", "FIRE", "火"}
    smoke_labels = {"smoke", "smog", "haze", "fumes", "Smoke", "SMOKE", "烟"}

    for name, model in models.items():
        if model is None:
            logger.warning(f"  {name}: NOT LOADED")
            continue

        classes = model.names  # dict: {0: 'fire', 1: 'smoke', ...}
        class_list = list(classes.values())

        # Check if this model can detect fire/smoke
        can_fire  = any(c.lower() in fire_labels  for c in class_list)
        can_smoke = any(c.lower() in smoke_labels for c in class_list)

        status = []
        if can_fire:  status.append("✓ fire")
        if can_smoke: status.append("✓ smoke")
        if not can_fire and not can_smoke:
            status.append("✗ NO fire/smoke classes found!")

        logger.info(f"  {name}")
        logger.info(f"    Classes: {class_list}")
        logger.info(f"    Status:  {' | '.join(status)}")
        logger.info("")

    logger.info("=" * 60)
    logger.info("If a model shows 'NO fire/smoke classes' it won't vote.")
    logger.info("Check its class names above and update vote.py _FIRE_LABELS")
    logger.info("or _SMOKE_LABELS to include those names.")
    logger.info("=" * 60)


def get_all_model_classes(registry) -> dict:
    """Return class info for all models as a dict (for /status endpoint)."""
    models = {
        "combined":   registry.combined_model,
        "context":    registry.context_model,
        "fire_only":  registry.fire_only_model,
        "smoke_only": registry.smoke_only_model,
        "extra1":     registry.extra_model_1,
        "extra2":     registry.extra_model_2,
    }

    result = {}
    fire_labels  = {"fire", "flame", "wildfire", "Fire", "FIRE", "火"}
    smoke_labels = {"smoke", "smog", "haze", "fumes", "Smoke", "SMOKE", "烟"}

    for slot, model in models.items():
        if model is None:
            result[slot] = {"loaded": False}
            continue

        class_list = list(model.names.values())
        can_fire   = any(c.lower() in fire_labels  for c in class_list)
        can_smoke  = any(c.lower() in smoke_labels for c in class_list)

        result[slot] = {
            "loaded":    True,
            "classes":   class_list,
            "can_fire":  can_fire,
            "can_smoke": can_smoke,
            "will_vote": can_fire or can_smoke,
        }

    return result
