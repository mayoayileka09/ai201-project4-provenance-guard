"""Confidence scoring and transparency-label generation.

This is where two independent signals become one honest verdict. The design
decision that drives everything: **what should the confidence number MEAN to a
reader?** Answer — it is the system's confidence in the *attribution it states*,
on a 0..1 scale, and it is deliberately easy to keep LOW. A 0.51 and a 0.95 must
produce visibly different labels, and signals that disagree must drag confidence
down rather than averaging into a false certainty.
"""

from config import (
    CONF_AI_LABEL,
    CONF_HUMAN_LABEL,
    THRESH_AI,
    THRESH_HUMAN,
    W_LLM,
    W_STYLO,
)


def combine_signals(llm_score: float, stylo_score: float) -> dict:
    """Combine the two AI-likelihoods into an attribution + confidence.

    Steps:
      1. p_ai   — weighted blend of the two signals (the LLM counts for more).
      2. verdict — asymmetric thresholds: it is *harder* to be called AI than to
         be cleared as human, because a false "AI" accusation is the costly error
         on a writing platform.
      3. confidence — the probability of the *stated direction* (max of p_ai and
         1 - p_ai, so it lives in [0.5, 1.0] and reads as "how sure we are which
         way this leans"), pulled back TOWARD 0.5 (a coin flip) in proportion to
         how much the two signals DISAGREE. Signals pointing the same way keep
         their strength; signals that contradict each other collapse toward 0.5.

    Returns a dict with p_ai, attribution, confidence, and the components.
    """
    p_ai = W_LLM * llm_score + W_STYLO * stylo_score

    # --- verdict (asymmetric) -------------------------------------------------
    if p_ai >= THRESH_AI:
        attribution = "likely_ai"
    elif p_ai <= THRESH_HUMAN:
        attribution = "likely_human"
    else:
        attribution = "uncertain"

    # --- confidence -----------------------------------------------------------
    p_dir = max(p_ai, 1.0 - p_ai)                   # prob. of the leaning side, in [0.5, 1]
    agreement = 1.0 - abs(llm_score - stylo_score)  # 1 when signals agree, 0 when opposite
    # Damp the distance above 0.5 by agreement: disagreement drags us back toward
    # the coin flip, but agreement leaves the strength intact.
    confidence = 0.5 + (p_dir - 0.5) * (0.5 + 0.5 * agreement)
    confidence = round(max(0.5, min(1.0, confidence)), 2)

    return {
        "p_ai": round(p_ai, 4),
        "attribution": attribution,
        "confidence": confidence,
        "p_dir": round(p_dir, 3),
        "agreement": round(agreement, 3),
    }


# ---------------------------------------------------------------------------
# Transparency label — the only part a reader on the platform actually sees.
# Exactly three variants. The text is verbatim in the README.
# ---------------------------------------------------------------------------

_LABEL_AI = (
    "🤖 Likely AI-generated. "
    "Our automated check found strong signs this text was produced by an AI tool "
    "(confidence: {pct}%). Automated detection isn't perfect — if you wrote this "
    "yourself, you can contest this label."
)

_LABEL_HUMAN = (
    "✍️ Likely human-written. "
    "Our automated check found strong signs this text was written by a person "
    "(confidence: {pct}%). This is an automated estimate, not a guarantee."
)

_LABEL_UNCERTAIN = (
    "❓ Not enough signal to say. "
    "Our automated check couldn't confidently tell whether this text is human- or "
    "AI-written, so we're not labelling it either way (confidence: {pct}%). "
    "When we're unsure, we say so rather than guess."
)


def make_label(attribution: str, confidence: float) -> dict:
    """Map (attribution, confidence) to one of exactly three label variants.

    A high-confidence verdict only earns a directional label if it clears the
    confidence bar for that direction. Anything below the bar — in EITHER
    direction — falls through to the uncertain label. The AI bar is higher than
    the human bar (the false-positive asymmetry again), so it takes more
    certainty to publicly call something AI than to clear it as human.
    """
    pct = int(round(confidence * 100))

    if attribution == "likely_ai" and confidence >= CONF_AI_LABEL:
        return {"variant": "high_confidence_ai", "text": _LABEL_AI.format(pct=pct)}

    if attribution == "likely_human" and confidence >= CONF_HUMAN_LABEL:
        return {"variant": "high_confidence_human", "text": _LABEL_HUMAN.format(pct=pct)}

    return {"variant": "uncertain", "text": _LABEL_UNCERTAIN.format(pct=pct)}


def classify(llm_score: float, stylo_score: float) -> dict:
    """Full scoring step: combine signals, then attach the transparency label."""
    combined = combine_signals(llm_score, stylo_score)
    label = make_label(combined["attribution"], combined["confidence"])
    combined["label"] = label
    return combined
