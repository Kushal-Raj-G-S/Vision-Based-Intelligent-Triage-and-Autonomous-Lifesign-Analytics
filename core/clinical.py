"""
VITAL — Deterministic Clinical Triage Engine
=============================================
Rule-grounded ESI classification and Compensated Shock scoring, computed
directly from extracted vitals in plain Python.

Why this file exists
─────────────────────
Previously, ESI level / shock flag / priority score were whatever the LLM
happened to emit as JSON at the end of a free-text CrewAI run, with a
silent hardcoded fallback (esi_level=3, priority_score=50, "General
Assessment") whenever parsing failed. That means the single most safety-
critical number in the system — the acuity level driving queue order —
was non-deterministic and occasionally just made up.

This module is now the system of record for that number. The LLM agents
in agents/ receive this assessment as authoritative input and are
instructed to *narrate and explain* it, not compute or override it.

Grounded in
───────────
- Emergency Severity Index (ESI), a five-level acuity scale used across
  US emergency departments (AHRQ ESI Implementation Handbook, public
  reference standard — see agents/config/tasks.yaml for the level table
  as specified in this project's own brief).
- The project's Compensated Shock rule: Tachycardia (HR > 100 bpm) +
  Tachypnea (RR > 20 br/min) occurring together.
- Baevsky Stress Index / HRV (RMSSD) thresholds already used elsewhere in
  this codebase (web/routes.py's report labelling) as secondary,
  lower-weight autonomic modulators.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger("vital.clinical")

# ── ESI acuity bands ──────────────────────────────────────────────────────────

ESI_LEVELS = {
    1: ("Resuscitation", "Immediate life-saving intervention required."),
    2: ("Emergent", "Should be seen within 10-15 minutes."),
    3: ("Urgent", "Should be seen within 30-60 minutes."),
    4: ("Semi-Urgent", "Should be seen within 1-2 hours."),
    5: ("Non-Urgent", "Routine care; can safely wait."),
}

# ── Clinical thresholds (adult, resting) ──────────────────────────────────────
# From this project's Triage Rule Table (project details.pdf) plus standard
# adult vital-sign reference ranges already used in web/routes.py._classify().

HR_TACHY = 100.0     # bpm — tachycardia threshold
HR_BRADY = 50.0      # bpm — clinically significant bradycardia
RR_TACHY = 20.0      # breaths/min — tachypnea threshold
RR_VERY_LOW = 8.0    # breaths/min — at or below: never called normal, always reviewed (NEWS2 red band). ESI/priority unchanged.
STRESS_CRITICAL = 150.0   # Baevsky Stress Index
STRESS_ELEVATED = 80.0
HRV_LOW = 20.0             # ms RMSSD — below this = reduced autonomic reserve
SQI_MIN_CONFIDENT = 40.0   # composite SQI below this = low-confidence vitals
RR_CONFIDENCE_LOW = 30.0   # rr_confidence (0-100) below this = respiration reading is unreliable

# ── Age-specific thresholds (children) ───────────────────────────────────────
# The adult numbers above are wrong for children: a resting 140 bpm is normal for a toddler and
# alarming for an adult, and an adult's "normal" 50-60 bpm is dangerous bradycardia in an infant.
#   * Tachycardia / tachypnea: ESI Implementation Handbook v4, "danger zone vital signs"
#     (<3 mo HR>180 RR>50; 3 mo-3 y HR>160 RR>40; 3-8 y HR>140 RR>30; >8 y HR>100 RR>20).
#   * Bradycardia: lower bound of the PALS (AHA) normal awake heart-rate range for the age group
#     (infant 100, toddler 98, preschool 80, school-age 75, adolescent 60).
# Each band: (upper age bound in years, exclusive; HR_TACHY, HR_BRADY, RR_TACHY, label).
AGE_BANDS = [
    (0.25, 180.0, 100.0, 50.0, "infant under 3 months"),
    (3.0,  160.0,  98.0, 40.0, "child 3 months to 3 years"),
    (8.0,  140.0,  80.0, 30.0, "child 3 to 8 years"),
    (13.0, 100.0,  75.0, 20.0, "child 8 to 13 years"),
    (18.0, 100.0,  60.0, 20.0, "adolescent 13 to 18 years"),
]
# What the camera pipeline can physically report (core/rppg.py: _BP_HIGH_CEIL = 3.0 Hz,
# _RR_BAND_HI_CAP_HZ = 0.80 Hz). A threshold at or above these can never trigger.
MEASURABLE_HR_MAX = 180.0
MEASURABLE_RR_MAX = 48.0


# ── Red-flag complaints ──────────────────────────────────────────────────────
# What the patient SAYS can be more urgent than what the camera sees: chest pain with a normal pulse is still an
# emergency. The ESI handbook places these "high-risk situations" at level 2 whatever the vital signs are. Fixed word
# patterns, no AI. When the wording is ambiguous the rule errs towards urgent; only a plain "no chest pain" is ignored.
RED_FLAGS = [
    ("chest pain", r"chest\s+(?:\w+\s+){0,2}?(?:pain\w*|ache|aching|tight\w*|pressure|heav\w+|hurt\w*|discomfort|burning)"
                   r"|(?:pain\w*|tight\w*|pressure|heaviness|hurt\w*|discomfort|ache|burning)\s+(?:\w+\s+){0,3}?chest|heart\s+attack"),
    ("trouble breathing", r"(?:trouble|difficult\w*|problem\w*|hard|struggl\w+|unable|not\s+able|can\s*not|can'?t|couldn'?t)\s+(?:\w+\s+){0,2}?breath\w*"
                          r"|short\w*\s+of\s+breath|breathless\w*|out\s+of\s+breath|breathing\s+(?:\w+\s+){0,2}?(?:difficult\w*|problem\w*|trouble|hard)|chok(?:e|ing)\b"),
    ("fainting or loss of consciousness", r"faint(?:ed|ing|s)?\b|pass(?:ed|ing)?\s+out|black(?:ed|ing)?\s*out|unconscious\w*|los(?:t|s|ing)\s+(?:of\s+)?conscious\w*|collaps\w+"),
    ("heavy bleeding", r"(?:heav\w+|severe\w*|lot\s+of|too\s+much|uncontroll\w+|non\s*-?\s*stop|continuous\w*)\s+(?:\w+\s+)?(?:bleed\w*|blood)"
                       r"|bleed\w*\s+(?:\w+\s+){0,2}?(?:heav\w+|a\s+lot|badly|too\s+much|not\s+stop\w*|won'?t\s+stop)"
                       r"|(?:vomit\w*|cough\w*|throw\w*\s+up)\s+(?:up\s+)?(?:some\s+)?blood"),
    ("possible stroke", r"\bstroke\b|(?:face|mouth)\s+(?:is\s+|has\s+)?(?:droop\w*|twist\w*)|slurr\w+|(?:weak\w*|numb\w*|paraly\w+)\s+(?:\w+\s+){0,3}?(?:one|left|right)\s+side|(?:one|left|right)\s+side\s+(?:\w+\s+){0,4}?(?:weak\w*|numb\w*|paraly\w+)"),
    ("seizure", r"seizure\w*|convulsion\w*|epilep\w+|(?:had|have|having|got|getting|get)\s+(?:a\s+fit|fits)\b"),
    ("severe allergic reaction", r"anaphyla\w+|(?:throat|tongue)\s+(?:is\s+)?(?:swell\w*|swollen|clos\w+)|(?:swell\w*|swollen)\s+(?:\w+\s+){0,2}?(?:throat|tongue)"),
    ("poisoning or overdose", r"overdos\w*|(?<!food )poison\w*|snake\s*-?\s*bit\w*"),
    ("risk of self-harm", r"suicid\w*|kill(?:ing)?\s+myself|end(?:ing)?\s+my\s+life|want\s+to\s+die\b|harm(?:ing)?\s+myself|hurt(?:ing)?\s+myself"),
]
_NOT_THIS = re.compile(r"\b(?:no|without|denies|(?:do|does|did)\s*n[o']?t\s+have|have\s*n[o']?t\s+had|haven'?t\s+had|not\s+having|never\s+had)\s+(?:any\s+|a\s+|the\s+)?(?:severe\s+|heavy\s+)?$")


def red_flags(complaint) -> list:
    """Names of the red flags found in the patient's own words, e.g. ["chest pain"]. Empty when there are none."""
    text = re.sub(r"\s+", " ", str(complaint or "").lower().replace("\u2019", "'"))
    found = []
    for part in re.split(r"[.,;!?\n]|\bbut\b", text):
        for name, pattern in RED_FLAGS:
            if name not in found and any(not _NOT_THIS.search(part[:m.start()]) for m in re.finditer(r"\b(?:" + pattern + ")", part)):
                found.append(name)
    return found


def thresholds_for_age(age_years):
    """(hr_tachy, hr_brady, rr_tachy, label) for this age; adult values when age is unknown/18+."""
    if age_years is not None and age_years >= 0:
        for upper, hr_t, hr_b, rr_t, label in AGE_BANDS:
            if age_years < upper:
                return hr_t, hr_b, rr_t, label
    return HR_TACHY, HR_BRADY, RR_TACHY, "adult"


@dataclass
class ClinicalAssessment:
    esi_level: int
    esi_category: str
    priority_score: int            # 1-100 queue priority, higher = more urgent
    is_shock: bool
    shock_risk_score: float        # 0-100 continuous risk (the interaction term)
    primary_diagnosis: str
    reasoning: list = field(default_factory=list)
    confidence: str = "MODERATE"   # LOW / MODERATE / HIGH — driven by signal quality
    needs_manual_review: bool = False

    def to_dict(self) -> dict:
        return {
            "esi_level": self.esi_level,
            "esi_category": self.esi_category,
            "priority_score": self.priority_score,
            "is_shock": self.is_shock,
            "shock_risk_score": round(self.shock_risk_score, 1),
            "primary_diagnosis": self.primary_diagnosis,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "needs_manual_review": self.needs_manual_review,
        }

    def narrative_context(self) -> str:
        """Render as plain text for injection into an LLM prompt."""
        lines = [
            f"DETERMINISTIC CLINICAL ASSESSMENT (authoritative — do not override):",
            f"  ESI Level: {self.esi_level} ({self.esi_category})",
            f"  Priority Score: {self.priority_score}/100",
            f"  Compensated Shock Flag: {'YES' if self.is_shock else 'NO'} "
            f"(interaction risk score: {self.shock_risk_score:.1f}/100)",
            f"  Primary Diagnosis: {self.primary_diagnosis}",
            f"  Confidence: {self.confidence}"
            + (" — FLAGGED FOR MANUAL REVIEW" if self.needs_manual_review else ""),
            "  Reasoning trace:",
        ]
        lines += [f"    - {r}" for r in self.reasoning] or ["    - (no contributing factors triggered)"]
        return "\n".join(lines)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _tachy_term(value: float, threshold: float, span: float) -> float:
    """0 at/below threshold, ramps linearly to 1 over `span` units above it."""
    if value <= threshold:
        return 0.0
    return _clamp01((value - threshold) / span)


def _brady_term(value: float, threshold: float, span: float) -> float:
    if value <= 0 or value >= threshold:
        return 0.0
    return _clamp01((threshold - value) / span)


def _priority(esi_level: int, shock_risk_score: float) -> int:
    """Monotonic with the ESI band; the continuous risk breaks ties within a band, so the queue is not a flat 5-bucket sort."""
    return max(1, min(100, int(round(_clamp01((6 - esi_level) / 5.0 * 0.7 + shock_risk_score / 100.0 * 0.3) * 100))))


def assess(hr: float, rr: float, *args, complaint: str | None = None, hr_sure: bool = True, **kwargs) -> ClinicalAssessment:
    """The assessment that drives the queue: the vital signs (`assess_vitals`) plus two fixed rules.

    1. `hr_sure=False` (the pulse models did not agree on one rate): the number means nothing, so it is not scored as a
       normal pulse. Level 3 with a manual check, exactly like a pulse that was not found at all.
    2. A red-flag complaint (see RED_FLAGS) is at least level 2 and always checked by hand, however normal the vitals look.
       It can only make a patient MORE urgent, never less.
    """
    result = assess_vitals(hr if hr_sure else 0.0, rr, *args, **kwargs)
    if not hr_sure:
        result.primary_diagnosis = "Heart rate not measured, manual check needed"
        result.reasoning = ["The pulse signal was not clear enough to give one heart rate, so none was used. Level 3 until a "
                            "member of staff has measured it by hand."]
    flags = red_flags(complaint)
    if flags:
        result.reasoning.insert(0, f"The patient reported: {', '.join(flags)}. This is a high-risk complaint, so the patient is "
                                   f"seen urgently whatever the camera measured.")
        result.needs_manual_review = True
        if result.esi_level > 2:
            result.esi_level, result.esi_category = 2, ESI_LEVELS[2][0]
            result.priority_score = _priority(2, result.shock_risk_score)
            result.primary_diagnosis = f"High-risk complaint: {', '.join(flags)}"
    return result


def assess_vitals(
    hr: float,
    rr: float,
    hrv: float = 0.0,
    stress_index: float = 0.0,
    sqi: float = 100.0,
    rr_confidence: float = 100.0,
    age_years: float | None = None,
) -> ClinicalAssessment:
    """
    Deterministic ESI level + Compensated Shock assessment from the VITAL SIGNS only. Callers use assess() above, which
    adds the patient's complaint and refuses to score a pulse the app is not sure of.

    Shock scoring — a real polynomial cross-correlation, not an AND-gate
    ────────────────────────────────────────────────────────────────────
    Compensated Shock is a *synergistic* condition: tachycardia AND
    tachypnea together indicate the body compensating for poor perfusion
    (faster pump + blowing off CO2). A boolean `HR>100 and RR>20` treats
    "HR 101, RR 21" identically to "HR 160, RR 35" — both trip the same
    flag with no sense of degree. Instead we compute a graded interaction
    term:

        shock_interaction = tachy_hr(HR) * tachy_rr(RR)   ∈ [0, 1]

    where tachy_hr/tachy_rr are each 0 at the clinical threshold and ramp
    toward 1 as the vital moves further into the abnormal range.
    Multiplying — rather than averaging or OR-ing — means risk only
    accumulates when BOTH vitals are elevated together; an isolated
    tachycardia with normal respiration scores near zero on this term,
    matching the physiological definition of *compensated* shock as a
    combined cardiorespiratory response rather than either sign alone.

    HRV (RMSSD) and the Baevsky Stress Index are folded in as secondary,
    lower-weight terms reflecting reduced autonomic reserve — they shift
    the composite risk score but cannot trigger the shock flag alone.

    `age_years` selects age-specific HR/RR limits (see AGE_BANDS). None = unknown = adult limits,
    which is what every caller that does not record age (dashboard, offline scripts) gets.
    """
    hr_tachy, hr_brady, rr_tachy, age_label = thresholds_for_age(age_years)
    is_child = age_label != "adult"
    # HR is the one vital this system can reliably extract from webcam rPPG
    # (documented real-video accuracy in CLAUDE.md); it's the only hard
    # requirement here. RR is NOT — respiration modulates the pulse signal
    # weakly, and the display/aggregation gate now zeroes rr whenever
    # rr_confidence can't clear a 30% reliability floor (see web/routes.py),
    # which happens routinely on otherwise-perfectly-good sessions. This
    # used to be `hr <= 0 or rr <= 0`, which meant EVERY session with an
    # unreliable RR reading — including ones with a confident, high-quality
    # HR reading — got thrown away entirely as "insufficient signal," never
    # reaching the isolated-tachycardia/bradycardia/normal branches below
    # that already handle rr=0 correctly (tachy_rr becomes 0, is_shock is
    # forced false since shock requires BOTH vitals elevated). Confirmed
    # against all 8 documented scenarios (see
    # scripts/evaluate_agent_reliability.py's SCENARIOS) — none of them
    # exercise "hr>0, rr=0", so none rely on the old combined gate.
    if hr <= 0:
        return ClinicalAssessment(
            esi_level=3,
            esi_category=ESI_LEVELS[3][0],
            priority_score=50,
            is_shock=False,
            shock_risk_score=0.0,
            primary_diagnosis="Insufficient signal for clinical assessment",
            reasoning=[
                "Heart rate could not be reliably extracted from the available "
                "video/session — defaulting to ESI 3 pending manual clinical "
                "assessment."
            ],
            confidence="LOW",
            needs_manual_review=True,
        )

    reasoning: list = []
    if is_child:
        reasoning.append(
            f"Age {age_years:g} y ({age_label}): age-specific limits applied — tachycardia >{hr_tachy:.0f} bpm, "
            f"bradycardia <{hr_brady:.0f} bpm, tachypnea >{rr_tachy:.0f} br/min."
        )
    if rr <= 0:
        reasoning.append(
            "Respiratory rate could not be reliably measured this session "
            "(insufficient RSA-modulation signal) — this assessment is based "
            "on heart rate alone. Compensated Shock requires both vitals and "
            "cannot be evaluated without a reliable RR reading."
        )

    tachy_hr = _tachy_term(hr, hr_tachy, span=40.0)   # saturates 40 bpm above the limit
    tachy_rr = _tachy_term(rr, rr_tachy, span=15.0)   # saturates 15 br/min above the limit
    brady_hr = _brady_term(hr, hr_brady, span=20.0)

    # Polynomial (multiplicative) cross-correlation — the actual
    # "Compensated Shock" synergy signal.
    shock_interaction = tachy_hr * tachy_rr

    # Autonomic secondary terms (weak evidence; cannot trigger shock alone)
    stress_term = (
        _clamp01((stress_index - STRESS_ELEVATED) / (STRESS_CRITICAL - STRESS_ELEVATED))
        if stress_index > 0 else 0.0
    )
    hrv_term = _clamp01((HRV_LOW - hrv) / HRV_LOW) if 0 < hrv < HRV_LOW else 0.0

    shock_risk_score = 100.0 * _clamp01(
        0.55 * shock_interaction +
        0.25 * max(tachy_hr, tachy_rr) +   # isolated single-vital elevation still counts, less heavily
        0.12 * stress_term +
        0.08 * hrv_term
    )

    # The project's Compensated Shock rule is a literal threshold AND
    # (HR > 100 bpm and RR > 20 br/min) — that stays the boolean flag, exactly
    # as specified. The continuous `shock_interaction` term above does NOT
    # gate this boolean; it instead grades *severity* once the flag is true
    # (a 105/22 borderline case and a 160/35 crisis case both flag `is_shock`,
    # but only the latter drives ESI to level 1 and priority near 100).
    is_shock = hr > hr_tachy and rr > rr_tachy

    if is_shock:
        reasoning.append(
            f"Compensated Shock criteria met: HR {hr:.0f} bpm (>{hr_tachy:.0f}, tachycardia) "
            f"AND RR {rr:.0f} br/min (>{rr_tachy:.0f}, tachypnea); interaction severity={shock_interaction:.2f}."
        )
        # Respiratory rate here is a proxy signal — respiratory sinus
        # arrhythmia riding on the pulse waveform, not a direct chest-motion
        # measurement — and is the noisiest channel this system produces.
        # A shock flag driven by a low-confidence RR reading (e.g. lighting,
        # talking, brief motion during capture) should be treated as
        # tentative, not confirmed, until re-measured under cleaner
        # conditions.
        if rr_confidence < RR_CONFIDENCE_LOW:
            reasoning.append(
                f"CAUTION: respiratory-rate confidence is {rr_confidence:.0f}% "
                f"(below the {RR_CONFIDENCE_LOW:.0f}% reliability floor) — this rr reading is a "
                f"proxy signal (respiratory sinus arrhythmia, not direct chest measurement) and "
                f"may be inflated by lighting, talking, or minor motion. Re-measure under still, "
                f"well-lit, silent conditions before treating this shock flag as confirmed."
            )
    elif tachy_hr > 0:
        reasoning.append(f"Isolated tachycardia: HR {hr:.0f} bpm (>{hr_tachy:.0f}), respiration normal.")
    elif tachy_rr > 0:
        reasoning.append(f"Isolated tachypnea: RR {rr:.0f} br/min (>{rr_tachy:.0f}), heart rate normal.")

    if brady_hr > 0:
        reasoning.append(f"Bradycardia present: HR {hr:.0f} bpm (<{hr_brady:.0f}).")
    if stress_term > 0:
        label = "CRITICAL" if stress_index > STRESS_CRITICAL else "ELEVATED"
        reasoning.append(f"Baevsky Stress Index {stress_index:.0f} — {label} autonomic load.")
    if hrv_term > 0:
        reasoning.append(f"HRV (RMSSD) {hrv:.1f} ms — reduced autonomic variability (<{HRV_LOW:.0f} ms).")

    # ── ESI mapping ────────────────────────────────────────────────
    if is_shock and shock_risk_score >= 70:
        esi_level = 1
    elif is_shock or shock_risk_score >= 55 or brady_hr >= 0.75:
        esi_level = 2
    elif shock_risk_score >= 25 or tachy_hr > 0 or tachy_rr > 0 or stress_term >= 0.5 or brady_hr > 0:
        esi_level = 3
    elif hrv_term > 0 or stress_term > 0:
        esi_level = 4
    else:
        esi_level = 5

    esi_category, _ = ESI_LEVELS[esi_level]

    priority_score = _priority(esi_level, shock_risk_score)

    if is_shock:
        primary_diagnosis = "Suspected Compensated Shock (Tachycardia + Tachypnea correlation)"
    elif tachy_hr > 0 and tachy_rr == 0:
        primary_diagnosis = "Isolated Tachycardia"
    elif tachy_rr > 0 and tachy_hr == 0:
        primary_diagnosis = "Isolated Tachypnea"
    elif brady_hr > 0:
        primary_diagnosis = "Bradycardia"
    elif esi_level >= 4:
        primary_diagnosis = "Vitals within normal physiological range"
    else:
        primary_diagnosis = "Mild autonomic/stress elevation — no acute cardiorespiratory red flags"

    # ── Confidence / manual-review gating on signal quality ─────────
    if sqi < SQI_MIN_CONFIDENT:
        confidence = "LOW"
        needs_manual_review = True
        reasoning.append(
            f"Signal Quality Index {sqi:.0f} is below the {SQI_MIN_CONFIDENT:.0f} confidence "
            f"floor — this classification should be confirmed by manual assessment."
        )
    elif sqi < 70:
        confidence = "MODERATE"
        needs_manual_review = False
    else:
        confidence = "HIGH"
        needs_manual_review = False

    if not is_child and 0 < rr <= RR_VERY_LOW and rr_confidence >= RR_CONFIDENCE_LOW:
        needs_manual_review = True
        if primary_diagnosis == "Vitals within normal physiological range":
            primary_diagnosis = "Low respiratory rate — check breathing now"
        reasoning.append(f"Respiratory rate {rr:.0f} br/min is very low (<={RR_VERY_LOW:.0f}). Count breaths by hand now.")

    # A Compensated Shock flag is the single highest-stakes output this
    # system produces. It should never be presented as a settled result
    # without a human confirming it — regardless of how "MODERATE" or
    # "HIGH" the overall signal-quality tier looks, since SQI measures
    # waveform cleanliness generically and does not specifically capture
    # respiratory-rate reliability (see the rr_confidence check above).
    if is_child:
        needs_manual_review = True
        reasoning.append(
            "Patient is a child: camera-derived vitals have only been validated on adults, so this "
            "result must be confirmed by a clinician."
        )
        if hr_tachy >= MEASURABLE_HR_MAX or rr_tachy >= MEASURABLE_RR_MAX:
            reasoning.append(
                f"At this age the danger limits (HR >{hr_tachy:.0f}, RR >{rr_tachy:.0f}) are at or above "
                f"what the camera can measure (about {MEASURABLE_HR_MAX:.0f} bpm / {MEASURABLE_RR_MAX:.0f} "
                f"br/min), so a dangerously fast rate could be missed. Measure manually."
            )

    if is_shock and not needs_manual_review:
        needs_manual_review = True
        reasoning.append(
            "Compensated Shock flags always require manual confirmation before acting on "
            "them, independent of signal-quality tier — this is a policy, not a confidence gap."
        )

    result = ClinicalAssessment(
        esi_level=esi_level,
        esi_category=esi_category,
        priority_score=priority_score,
        is_shock=is_shock,
        shock_risk_score=shock_risk_score,
        primary_diagnosis=primary_diagnosis,
        reasoning=reasoning,
        confidence=confidence,
        needs_manual_review=needs_manual_review,
    )
    log.info(
        "Clinical assessment: ESI=%d shock=%s risk=%.1f priority=%d confidence=%s",
        result.esi_level, result.is_shock, result.shock_risk_score,
        result.priority_score, result.confidence,
    )
    return result
