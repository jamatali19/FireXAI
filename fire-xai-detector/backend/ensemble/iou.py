"""
IoU (Intersection over Union) utilities
----------------------------------------
Used by the ensemble to check whether bounding boxes from different
models are pointing at the same region in the image.

If fire model and smoke model both draw a box over the same area
(IoU > threshold), they are confirming the same event — confidence goes up.
If their boxes don't overlap at all, they are seeing different things — 
confidence stays separate.
"""


def compute_iou(box_a: dict, box_b: dict) -> float:
    """
    Compute IoU between two bounding boxes.
    Each box is a dict with keys: x1, y1, x2, y2
    Returns float in [0.0, 1.0]
    """
    ax1, ay1, ax2, ay2 = box_a["x1"], box_a["y1"], box_a["x2"], box_a["y2"]
    bx1, by1, bx2, by2 = box_b["x1"], box_b["y1"], box_b["x2"], box_b["y2"]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def find_overlapping_pairs(
    boxes_a: list[dict],
    boxes_b: list[dict],
    iou_threshold: float = 0.30,
) -> list[tuple[dict, dict, float]]:
    """
    Find all pairs (box_from_a, box_from_b) whose IoU exceeds threshold.
    Returns list of (box_a, box_b, iou_score).
    Lower threshold (0.30) is intentional — boxes from different models
    won't be pixel-perfect matches even for the same fire region.
    """
    pairs = []
    for a in boxes_a:
        for b in boxes_b:
            iou = compute_iou(a, b)
            if iou >= iou_threshold:
                pairs.append((a, b, iou))
    return pairs


def merge_boxes(box_a: dict, box_b: dict) -> dict:
    """
    Merge two overlapping boxes into one by taking the union (outer boundary).
    The merged box gets the average confidence and both source labels.
    """
    return {
        "x1": min(box_a["x1"], box_b["x1"]),
        "y1": min(box_a["y1"], box_b["y1"]),
        "x2": max(box_a["x2"], box_b["x2"]),
        "y2": max(box_a["y2"], box_b["y2"]),
        "confidence": (box_a["confidence"] + box_b["confidence"]) / 2,
        "label": box_a["label"],
        "source": "ensemble",
    }
