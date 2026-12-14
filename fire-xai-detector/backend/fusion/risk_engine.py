"""
Risk Fusion Engine
------------------
Combines:
  - EnsembleResult  (cross-validated fire/smoke detections)
  - ContextResult   (surrounding objects)

Verdict from ensemble directly feeds severity scoring:
  STRONG    → starts at HIGH, can escalate to CRITICAL with context
  CONFIRMED → starts at MEDIUM, escalates with context
  POSSIBLE  → starts at LOW, escalates slightly with context
  NONE      → NONE

Rule-based and fully auditable — add new rules at the bottom.
"""
from dataclasses import dataclass, field
from enum import Enum

from detectors.context_detector import ContextResult, CONTEXT_RISK_WEIGHTS
from ensemble.vote import EnsembleResult, _FIRE_LABELS, verdict_to_consensus

CONTEXT_RISK_CAP = 0.24  # Cap Rule 5 context proximity term to prevent saturation in dense scenes


class SeverityLevel(str, Enum):
    NONE     = "NONE"
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_THRESHOLDS = {
    SeverityLevel.NONE:     (0.00, 0.15),
    SeverityLevel.LOW:      (0.15, 0.35),
    SeverityLevel.MEDIUM:   (0.35, 0.60),
    SeverityLevel.HIGH:     (0.60, 0.80),
    SeverityLevel.CRITICAL: (0.80, 1.01),
}

SEVERITY_COLORS = {
    SeverityLevel.NONE:     "#6b7280",
    SeverityLevel.LOW:      "#f59e0b",
    SeverityLevel.MEDIUM:   "#f97316",
    SeverityLevel.HIGH:     "#ef4444",
    SeverityLevel.CRITICAL: "#7c3aed",
}

RECOMMENDED_ACTIONS = {
    SeverityLevel.NONE:     ["Continue monitoring.", "No action required."],
    SeverityLevel.LOW:      ["Verify alert visually.", "Increase monitoring frequency."],
    SeverityLevel.MEDIUM:   ["Dispatch inspection team.", "Prepare suppression equipment."],
    SeverityLevel.HIGH:     ["Activate emergency response.", "Evacuate nearby area.", "Contact fire department."],
    SeverityLevel.CRITICAL: ["IMMEDIATE evacuation.", "Call emergency services NOW.", "Activate all suppression systems."],
}


@dataclass
class RiskAssessment:
    severity:         SeverityLevel
    score:            float
    color:            str
    reasoning:        list[str]
    actions:          list[str]
    fire_detected:    bool
    smoke_detected:   bool
    context_objects:  list[str]
    high_risk_objects: list[str]
    ensemble_verdict: str
    cross_confirmed:  bool
    models_agreed:    int
    consensus_tier:   str = "NONE"

    def to_dict(self) -> dict:
        return {
            "severity":          self.severity.value,
            "score":             round(self.score, 4),
            "color":             self.color,
            "reasoning":         self.reasoning,
            "actions":           self.actions,
            "fire_detected":     self.fire_detected,
            "smoke_detected":    self.smoke_detected,
            "context_objects":   self.context_objects,
            "high_risk_objects": self.high_risk_objects,
            "ensemble_verdict":  self.ensemble_verdict,
            "consensus_tier":    self.consensus_tier,
            "cross_confirmed":   self.cross_confirmed,
            "models_agreed":     self.models_agreed,
        }


class RiskFusionEngine:

    def assess(
        self,
        ensemble: EnsembleResult,
        context:  ContextResult,
    ) -> RiskAssessment:

        score, reasoning = self._compute_score(ensemble, context)
        severity = self._to_severity(score)

        return RiskAssessment(
            severity          = severity,
            score             = min(score, 1.0),
            color             = SEVERITY_COLORS[severity],
            reasoning         = reasoning,
            actions           = RECOMMENDED_ACTIONS[severity],
            fire_detected     = ensemble.has_fire,
            smoke_detected    = ensemble.has_smoke,
            context_objects   = [d.label for d in context.detections],
            high_risk_objects = [d.label for d in context.risk_objects],
            ensemble_verdict  = ensemble.verdict,
            consensus_tier    = getattr(ensemble, "consensus_tier", verdict_to_consensus(ensemble.verdict)),
            cross_confirmed   = ensemble.cross_confirmed,
            models_agreed     = ensemble.models_fired,
        )

    def _compute_score(
        self,
        ensemble: EnsembleResult,
        context:  ContextResult,
    ) -> tuple[float, list[str]]:

        score = 0.0
        reasoning = []

        if not ensemble.detections:
            reasoning.append("No fire or smoke detected by any model.")
            return score, reasoning

        # ── Rule 1: Base score from ensemble verdict ───────────────────────
        verdict_base = {
            "STRONG":    0.60,
            "CONFIRMED": 0.40,
            "POSSIBLE":  0.20,
            "NONE":      0.00,
        }
        base = verdict_base.get(ensemble.verdict, 0.0)
        score += base

        if ensemble.verdict == "STRONG":
            reasoning.append(
                f"Multiple models cross-confirmed detection with high confidence "
                f"({ensemble.ensemble_conf:.0%}). Verdict: STRONG."
            )
        elif ensemble.verdict == "CONFIRMED":
            reasoning.append(
                f"{ensemble.models_fired} models agreed on the same region. "
                f"Cross-confirmed detection."
            )
        elif ensemble.verdict == "POSSIBLE":
            reasoning.append(
                f"Minimum multi-model threshold met ({ensemble.ensemble_conf:.0%} confidence), "
                f"below majority consensus."
            )

        # ── Rule 2: Cross-confirmation bonus ──────────────────────────────
        if ensemble.cross_confirmed:
            score += 0.10
            reasoning.append("Cross-model confirmation adds reliability bonus.")

        # ── Rule 3: Fire + smoke together ─────────────────────────────────
        if ensemble.has_fire and ensemble.has_smoke:
            score += 0.12
            reasoning.append("Both fire and smoke detected simultaneously — escalated risk.")

        # ── Rule 4: Ensemble confidence top-up ────────────────────────────
        score += ensemble.ensemble_conf * 0.15

        # ── Rule 5: Context object risk (capped at 0.24) ──────────────────
        if context.enabled:
            context_score = 0.0
            for obj in context.detections:
                weight = CONTEXT_RISK_WEIGHTS.get(
                    obj.label.lower(), CONTEXT_RISK_WEIGHTS["default"]
                )
                context_score += weight * 0.12
                if weight >= 0.85:
                    reasoning.append(
                        f"High-risk object near fire zone: '{obj.label}' "
                        f"(risk weight {weight})."
                    )
            capped_context = min(context_score, CONTEXT_RISK_CAP)
            score += capped_context
            if context_score > CONTEXT_RISK_CAP:
                reasoning.append(
                    f"Context proximity contribution capped at {CONTEXT_RISK_CAP:.2f} "
                    f"(uncapped {context_score:.2f}) to prevent saturation."
                )

        # ── Rule 6: Multiple fire regions ─────────────────────────────────
        fire_count = sum(1 for d in ensemble.detections if d.label in _FIRE_LABELS)
        if fire_count > 1:
            bonus = min(fire_count * 0.04, 0.12)
            score += bonus
            reasoning.append(f"{fire_count} separate fire regions detected.")

        return score, reasoning

    def _to_severity(self, score: float) -> SeverityLevel:
        for level, (lo, hi) in SEVERITY_THRESHOLDS.items():
            if lo <= score < hi:
                return level
        return SeverityLevel.CRITICAL
