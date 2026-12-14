"""
Context Veto
------------
If the context model detects objects that are KNOWN false positive triggers
for fire/smoke models in the same image region, the fire detection is vetoed.

Examples:
  - Orange fruit  → orange color mimics fire
  - Banana        → yellow color mimics fire  
  - Pizza         → warm colors
  - Person (skin) → skin tone mimics fire/smoke in some models
  - Sunset/sky    → handled by checking if NO context objects at all

This runs AFTER the ensemble vote and BEFORE the risk engine.
It overrides the ensemble verdict if a veto condition is met.
"""
from loguru import logger
from ensemble.iou import compute_iou
from ensemble.vote import STRONG_RATIO, CONFIRM_RATIO, verdict_to_consensus


# Objects that commonly trigger false fire detections
# These are COCO class names as detected by yolo26x/context model
VETO_OBJECTS = {
    # Food with warm colors
    "orange", "banana", "apple", "pizza", "hot dog",
    "carrot", "sandwich", "donut", "cake",
    # Other known false triggers  
    "traffic light", "stop sign", "fire hydrant",
    "sports ball", "frisbee", "kite",
}

# If context detects these AND fire is detected → veto
# IoU threshold to consider "same region"
VETO_IOU_THRESHOLD = 0.15   # loose — context box may be bigger than fire box


def apply_context_veto(ensemble_result, context_result) -> tuple:
    """
    Check if any context detection vetoes an ensemble fire detection.
    Returns (vetoed: bool, veto_reason: str, filtered_ensemble_result)
    """
    if not ensemble_result.detections:
        return False, "", ensemble_result

    if not context_result.enabled or not context_result.detections:
        return False, "", ensemble_result

    # Get context objects that are veto triggers
    veto_detections = [
        d for d in context_result.detections
        if d.label.lower() in VETO_OBJECTS
    ]

    if not veto_detections:
        return False, "", ensemble_result

    # Check IoU overlap between fire detections and veto objects
    vetoed_indices: set[int] = set()
    vetoed_fire = []
    veto_reasons = []

    for idx, fire_det in enumerate(ensemble_result.detections):
        fire_box = {"x1": fire_det.x1, "y1": fire_det.y1,
                    "x2": fire_det.x2, "y2": fire_det.y2}

        for ctx_det in veto_detections:
            ctx_box = {"x1": ctx_det.x1, "y1": ctx_det.y1,
                       "x2": ctx_det.x2, "y2": ctx_det.y2}

            iou = compute_iou(fire_box, ctx_box)
            if iou >= VETO_IOU_THRESHOLD:
                reason = (
                    f"Context model detected '{ctx_det.label}' "
                    f"(IoU={iou:.2f}) in same region as fire detection. "
                    f"False positive suppressed."
                )
                vetoed_indices.add(idx)
                vetoed_fire.append(fire_det)
                veto_reasons.append(reason)
                logger.info(f"  CONTEXT VETO: {reason}")
                break

    if not vetoed_fire:
        return False, "", ensemble_result

    # Remove vetoed detections from result by exact index
    from copy import deepcopy
    filtered = deepcopy(ensemble_result)
    filtered.detections = [
        d for idx, d in enumerate(filtered.detections)
        if idx not in vetoed_indices
    ]
    filtered.suppressed = list(filtered.suppressed) + deepcopy(vetoed_fire)
    filtered.has_fire   = any(d.label in {"fire","flame","wildfire","Fire","FIRE","火"}
                               for d in filtered.detections)
    filtered.has_smoke  = any(d.label in {"smoke","smog","haze","fumes","Smoke","SMOKE","烟"}
                               for d in filtered.detections)

    if not filtered.detections:
        filtered.verdict         = "NONE"
        filtered.consensus_tier  = "NONE"
        filtered.ensemble_conf   = 0.0
        filtered.cross_confirmed = False
    else:
        filtered.ensemble_conf   = filtered.detections[0].confidence
        filtered.cross_confirmed = any(d.cross_confirmed for d in filtered.detections)
        if any(d.agreement_ratio >= STRONG_RATIO for d in filtered.detections):
            filtered.verdict = "STRONG"
        elif any(d.agreement_ratio >= CONFIRM_RATIO for d in filtered.detections):
            filtered.verdict = "CONFIRMED"
        else:
            filtered.verdict = "POSSIBLE"
        filtered.consensus_tier = verdict_to_consensus(filtered.verdict)

    combined_reason = " | ".join(veto_reasons)
    return True, combined_reason, filtered
