"""Central configuration for Provenance Guard.

Everything that another module needs to agree on — the model name, the storage
location, the decision thresholds, the signal weights — lives here so there is a
single source of truth. The scoring thresholds in particular are referenced both
by the scoring logic and by the README, so changing a number here changes the
documented behaviour in exactly one place.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM signal
# ---------------------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"

# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
DB_FILE = os.getenv("PROVENANCE_DB", "provenance.db")

# ---------------------------------------------------------------------------
# Signal weighting
# ---------------------------------------------------------------------------
# Both signals emit an "AI-likelihood" in [0, 1]. The LLM carries more weight
# because it reasons about semantics, which is the more discriminative property;
# stylometry is a cheap, independent structural check that is noisier (and is
# fooled by formal humans / lightly-edited AI — see README known limitations).
W_LLM = 0.65
W_STYLO = 0.35

# ---------------------------------------------------------------------------
# Decision thresholds (deliberately asymmetric — see README §Confidence scoring)
# ---------------------------------------------------------------------------
# On a creative-writing platform a FALSE POSITIVE (calling a human's work AI) is
# the costly error, so the bar to *accuse* of AI is higher than the bar to clear
# someone as human. The "uncertain" band is wide and sits on the AI side.
THRESH_AI = 0.65       # p_ai must clear this to ever say "likely AI"
THRESH_HUMAN = 0.40    # p_ai at or below this says "likely human"

# Confidence a verdict must reach before it earns a *high-confidence* label.
# The AI bar is higher than the human bar — same asymmetry, applied again.
CONF_AI_LABEL = 0.70
CONF_HUMAN_LABEL = 0.60

# ---------------------------------------------------------------------------
# Rate limiting (documented in README §Rate limiting)
# ---------------------------------------------------------------------------
SUBMIT_RATE_LIMIT = "10 per minute;100 per day"
