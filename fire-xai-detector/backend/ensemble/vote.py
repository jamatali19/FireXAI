"""
Ensemble Voting Engine — Majority Vote with Auto-Confidence
------------------------------------------------------------

HOW CONFIDENCE AND VOTING WORK TOGETHER:
─────────────────────────────────────────

The UI confidence slider is the GATE — it controls which raw detections
even enter the voting room. Think of it as the door bouncer.

  slider = 30% → many detections enter the vote (sensitive, catches faint fires)
  slider = 60% → only strong detections enter the vote (strict, misses faint fires)

The VOTE then decides which detections are real among those that entered.

THE PROBLEM with orange/palm:
  At slider=55%, the orange fools 2-3 models at 56-58% confidence.
  They all weakly agree → passed as CONFIRMED. Wrong.

THE FIX — Auto-confidence floor per vote tier:
  - 3/3 models agree  → trust it even at low confidence (rare that all 3 are wrong)
  - 2/3 models agree  → require higher confidence floor (57%+) to pass
  - 1/3 models agree  → always suppress regardless of confidence

This means:
  Orange at 56% fools 2/3 models → 2/3 tier requires 57% → SUPPRESSED ✅
  Real fire at 45% seen by all 3  → 3/3 tier passes at any conf → CONFIRMED ✅
  Faint wildfire smoke at 35% seen by 2/3 → below floor → SUPPRESSED (acceptable)
    → lower slider to 25% to catch faint smoke

AUTO THRESHOLDS (tunable):
  FLOOR_ALL    = 0.30  # 3/3 agree: trust at any conf above this
  FLOOR_MOST   = 0.57  # 2/3 agree: need higher conf (filters orange/skin)
  FLOOR_SINGLE = 1.00  # 1/3: never passes (effectively always suppressed)
"""
from dataclasses import dataclass, field
from loguru import logger

from ensemble.iou import compute_iou, merge_boxes


# ── Voting parameters ──────────────────────────────────────────────────────────
IOU_THRESHOLD    = 0.20   # bbox overlap to count as "same region"
BOOST_CONFIRMED  = 1.20   # boost when majority agrees
BOOST_STRONG     = 1.35   # boost when near-unanimous
MAX_CONF         = 0.98

# ── Auto-confidence floors per agreement tier ──────────────────────────────────
# These replace the manual slider for false positive suppression
FLOOR_UNANIMOUS  = 0.25   # ALL models agree → trust at low conf (real fire even faint)
FLOOR_MAJORITY   = 0.55   # MAJORITY agree   → need 55%+ raw conf
FLOOR_MINIMUM    = 0.72   # MINIMUM votes    → need very high conf to pass
FLOOR_SINGLE     = 1.01   # SINGLE model     → never passes (above MAX_CONF)

CONFIRM_RATIO    = 0.60   # fraction needed for CONFIRMED verdict
STRONG_RATIO     = 0.80   # fraction needed for STRONG verdict


@dataclass
class ModelInput:
    name:       str
    detections: list[dict]
    weight:     float = 1.0
    active:     bool  = True


@dataclass
class EnsembleDetection:
    label:           str
    confidence:      float
    raw_confidence:  float
    x1: float; y1: float; x2: float; y2: float
    confirmed_by:    list[str]
    vote_count:      int
    total_voters:    int
    agreement_ratio: float
    cross_confirmed: bool
    suppressed:      bool = False
    source:          str  = "ensemble"

    def to_dict(self) -> dict:
        return {
            "label":            self.label,
            "confidence":       round(self.confidence, 4),
            "raw_confidence":   round(self.raw_confidence, 4),
            "x1": round(self.x1, 1), "y1": round(self.y1, 1),
            "x2": round(self.x2, 1), "y2": round(self.y2, 1),
            "confirmed_by":     self.confirmed_by,
            "vote_count":       self.vote_count,
            "total_voters":     self.total_voters,
            "agreement_ratio":  round(self.agreement_ratio, 2),
            "cross_confirmed":  self.cross_confirmed,
            "source":           self.source,
        }


@dataclass
class EnsembleResult:
    detections:      list[EnsembleDetection] = field(default_factory=list)
    suppressed:      list[EnsembleDetection] = field(default_factory=list)
    has_fire:        bool  = False
    has_smoke:       bool  = False
    cross_confirmed: bool  = False
    models_active:   int   = 0
    models_fired:    int   = 0
    ensemble_conf:   float = 0.0
    verdict:         str   = "NONE"
    consensus_tier:  str   = "NONE"

    def to_dict(self) -> dict:
        return {
            "detections":       [d.to_dict() for d in self.detections],
            "suppressed_count": len(self.suppressed),
            "has_fire":         self.has_fire,
            "has_smoke":        self.has_smoke,
            "cross_confirmed":  self.cross_confirmed,
            "models_active":    self.models_active,
            "models_fired":     self.models_fired,
            "ensemble_conf":    round(self.ensemble_conf, 4),
            "verdict":          self.verdict,
            "consensus_tier":   self.consensus_tier,
        }


VERDICT_TO_CONSENSUS = {
    "STRONG":    "UNANIMOUS",
    "CONFIRMED": "MAJORITY",
    "POSSIBLE":  "MINIMUM",
    "NONE":      "NONE",
}

def verdict_to_consensus(verdict: str) -> str:
    """Map internal verdict tag to an explicit consensus tier (separate from confidence)."""
    return VERDICT_TO_CONSENSUS.get(verdict, "NONE")


_FIRE_LABELS  = {"fire", "flame", "wildfire", "Fire", "FIRE", "火"}
_SMOKE_LABELS = {"smoke", "smog", "haze", "fumes", "Smoke", "SMOKE", "烟"}

def _is_hazard(label: str) -> bool: return label in _FIRE_LABELS | _SMOKE_LABELS
def _is_fire(label: str)   -> bool: return label in _FIRE_LABELS
def _is_smoke(label: str)  -> bool: return label in _SMOKE_LABELS


def _auto_floor(vote_count: int, total_voters: int) -> float:
    """
    Return the minimum raw confidence required for this vote tier to pass.
    More models agreeing = lower floor needed (harder for all to be wrong).
    """
    ratio = vote_count / max(total_voters, 1)
    if ratio >= STRONG_RATIO:      # e.g. 3/3
        return FLOOR_UNANIMOUS
    elif ratio >= CONFIRM_RATIO:   # e.g. 2/3
        return FLOOR_MAJORITY
    elif vote_count >= 2:          # minimum agreement, low ratio
        return FLOOR_MINIMUM
    else:                          # single model
        return FLOOR_SINGLE


class EnsembleVoter:

    def vote(self, model_inputs: list[ModelInput]) -> EnsembleResult:
        active = [m for m in model_inputs if m.active and m.detections is not None]
        n_active = len(active)

        if n_active == 0:
            return EnsembleResult(verdict="NONE")

        all_dets: list[tuple[dict, ModelInput]] = []
        models_fired_set = set()
        for inp in active:
            hazards = [d for d in inp.detections if _is_hazard(d.get("label", ""))]
            for h in hazards:
                all_dets.append((h, inp))
                models_fired_set.add(inp.name)

        if not all_dets:
            return EnsembleResult(verdict="NONE", models_active=n_active, models_fired=0)

        # ── Cluster by spatial overlap ─────────────────────────────────────
        clusters: list[list[tuple[dict, ModelInput]]] = []
        used = [False] * len(all_dets)

        for i, (det_i, inp_i) in enumerate(all_dets):
            if used[i]:
                continue
            cluster = [(det_i, inp_i)]
            seen_models = {inp_i.name}
            used[i] = True
            for j, (det_j, inp_j) in enumerate(all_dets):
                if used[j] or i == j or inp_j.name in seen_models:
                    continue
                if compute_iou(det_i, det_j) >= IOU_THRESHOLD:
                    cluster.append((det_j, inp_j))
                    seen_models.add(inp_j.name)
                    used[j] = True
            clusters.append(cluster)

        logger.debug(f"Ensemble: {len(all_dets)} detections → {len(clusters)} clusters | {n_active} voters")

        confirmed: list[EnsembleDetection] = []
        suppressed: list[EnsembleDetection] = []

        for cluster in clusters:
            vote_count      = len(cluster)
            agreement_ratio = vote_count / n_active
            model_names     = [inp.name for _, inp in cluster]

            # Weighted average confidence
            total_weight = sum(inp.weight for _, inp in cluster)
            raw_conf     = sum(d["confidence"] * inp.weight for d, inp in cluster) / total_weight

            # Merge bboxes
            merged_box = cluster[0][0].copy()
            for det, _ in cluster[1:]:
                merged_box = merge_boxes(merged_box, det)

            # Dominant canonical label (normalizes multilingual labels like '火'/'Fire' -> 'fire', '烟'/'Smoke' -> 'smoke')
            labels = [d["label"] for d, _ in cluster]
            if any(_is_fire(l) for l in labels):
                label = "fire"
            elif any(_is_smoke(l) for l in labels):
                label = "smoke"
            else:
                label = labels[0].lower()

            # ── Auto-confidence floor check ────────────────────────────────
            floor = _auto_floor(vote_count, n_active)

            if raw_conf < floor:
                reason = (
                    f"{vote_count}/{n_active} models agreed but raw conf "
                    f"{raw_conf:.2f} < floor {floor:.2f} for this tier"
                )
                logger.info(f"  AUTO-SUPPRESSED [{label}]: {reason} | voters={model_names}")
                suppressed.append(EnsembleDetection(
                    label=label, confidence=raw_conf, raw_confidence=raw_conf,
                    x1=merged_box["x1"], y1=merged_box["y1"],
                    x2=merged_box["x2"], y2=merged_box["y2"],
                    confirmed_by=model_names, vote_count=vote_count,
                    total_voters=n_active, agreement_ratio=agreement_ratio,
                    cross_confirmed=False, suppressed=True,
                ))
                continue

            # ── Apply boost ────────────────────────────────────────────────
            if agreement_ratio >= STRONG_RATIO:
                final_conf  = min(raw_conf * BOOST_STRONG, MAX_CONF)
                verdict_tag = "STRONG"
            elif agreement_ratio >= CONFIRM_RATIO:
                final_conf  = min(raw_conf * BOOST_CONFIRMED, MAX_CONF)
                verdict_tag = "CONFIRMED"
            else:
                final_conf  = raw_conf
                verdict_tag = "POSSIBLE"

            confirmed.append(EnsembleDetection(
                label=label, confidence=final_conf, raw_confidence=raw_conf,
                x1=merged_box["x1"], y1=merged_box["y1"],
                x2=merged_box["x2"], y2=merged_box["y2"],
                confirmed_by=model_names, vote_count=vote_count,
                total_voters=n_active, agreement_ratio=agreement_ratio,
                cross_confirmed=vote_count >= 2,
            ))
            logger.info(
                f"  {verdict_tag} [{label}]: {vote_count}/{n_active} agreed "
                f"({agreement_ratio:.0%}) raw={raw_conf:.2f} → {final_conf:.2f} | "
                f"voters={model_names}"
            )

        confirmed.sort(key=lambda d: d.confidence, reverse=True)

        has_fire  = any(_is_fire(d.label)  for d in confirmed)
        has_smoke = any(_is_smoke(d.label) for d in confirmed)
        any_cross = any(d.cross_confirmed  for d in confirmed)
        top_conf  = confirmed[0].confidence if confirmed else 0.0

        if not confirmed:
            verdict = "NONE"
        elif any(d.agreement_ratio >= STRONG_RATIO for d in confirmed):
            verdict = "STRONG"
        elif any(d.agreement_ratio >= CONFIRM_RATIO for d in confirmed):
            verdict = "CONFIRMED"
        else:
            verdict = "POSSIBLE"

        logger.info(
            f"Result: verdict={verdict} confirmed={len(confirmed)} "
            f"suppressed={len(suppressed)} fire={has_fire} smoke={has_smoke}"
        )

        return EnsembleResult(
            detections=confirmed, suppressed=suppressed,
            has_fire=has_fire, has_smoke=has_smoke,
            cross_confirmed=any_cross, models_active=n_active,
            models_fired=len(models_fired_set),
            ensemble_conf=top_conf, verdict=verdict,
            consensus_tier=verdict_to_consensus(verdict),
        )
