"""SQLite storage: the submissions table and the structured audit log.

Two tables, one file (`provenance.db`):

  submissions — the current state of each piece of content (its decision and its
                status, which the appeal flow flips to "under_review").
  audit_log   — an append-only, structured record of every decision and every
                appeal. This is the canonical record the project asks for: every
                attribution decision, the signals it used, and any appeal.

Using a database (not print statements) is the requirement; SQLite is chosen
because it is built into Python, gives us the atomic status update the appeal
flow needs, and serialises cleanly to JSON for GET /log.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from config import DB_FILE


def _conn():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                content_id   TEXT PRIMARY KEY,
                creator_id   TEXT NOT NULL,
                text         TEXT NOT NULL,
                attribution  TEXT NOT NULL,
                confidence   REAL NOT NULL,
                p_ai         REAL NOT NULL,
                llm_score    REAL NOT NULL,
                stylo_score  REAL NOT NULL,
                label_variant TEXT NOT NULL,
                status       TEXT NOT NULL,
                created_at   TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type  TEXT NOT NULL,
                content_id  TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                payload     TEXT NOT NULL
            )
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _audit(event_type: str, content_id: str, payload: dict) -> None:
    with _conn() as conn:
        conn.execute(
            "INSERT INTO audit_log (event_type, content_id, timestamp, payload) VALUES (?, ?, ?, ?)",
            (event_type, content_id, _now(), json.dumps(payload)),
        )


# ---------------------------------------------------------------------------
# Submissions
# ---------------------------------------------------------------------------

def record_submission(creator_id: str, text: str, result: dict) -> dict:
    """Persist a new submission and write its classification to the audit log.

    `result` is the dict returned by scoring.classify plus the raw signal dicts.
    Returns the stored record (including the generated content_id).
    """
    content_id = str(uuid.uuid4())
    created_at = _now()
    combined = result["combined"]
    llm = result["llm"]
    stylo = result["stylo"]

    record = {
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution": combined["attribution"],
        "confidence": combined["confidence"],
        "p_ai": combined["p_ai"],
        "llm_score": llm["score"],
        "stylo_score": stylo["score"],
        "label_variant": combined["label"]["variant"],
        "status": "classified",
        "created_at": created_at,
    }

    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO submissions
              (content_id, creator_id, text, attribution, confidence, p_ai,
               llm_score, stylo_score, label_variant, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                content_id, creator_id, text, record["attribution"],
                record["confidence"], record["p_ai"], record["llm_score"],
                record["stylo_score"], record["label_variant"],
                record["status"], created_at,
            ),
        )

    # Structured audit entry for the decision itself.
    _audit(
        "classification",
        content_id,
        {
            "content_id": content_id,
            "creator_id": creator_id,
            "timestamp": created_at,
            "attribution": record["attribution"],
            "confidence": record["confidence"],
            "p_ai": record["p_ai"],
            "signals": {
                "llm": {"score": llm["score"], "reason": llm.get("reason"), "available": llm.get("available")},
                "stylometric": {"score": stylo["score"], "metrics": stylo.get("metrics")},
            },
            "label_variant": record["label_variant"],
            "status": record["status"],
        },
    )
    return record


def get_submission(content_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM submissions WHERE content_id = ?", (content_id,)
        ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Appeals
# ---------------------------------------------------------------------------

def record_appeal(content_id: str, creator_reasoning: str) -> dict | None:
    """Flip a submission to 'under_review' and log the appeal next to the
    original decision. Returns the updated record, or None if unknown id.
    """
    record = get_submission(content_id)
    if record is None:
        return None

    appealed_at = _now()
    with _conn() as conn:
        conn.execute(
            "UPDATE submissions SET status = ? WHERE content_id = ?",
            ("under_review", content_id),
        )

    # The appeal entry carries BOTH the creator's reasoning and a snapshot of the
    # original decision, so a reviewer opening the log sees them side by side.
    _audit(
        "appeal",
        content_id,
        {
            "content_id": content_id,
            "creator_id": record["creator_id"],
            "timestamp": appealed_at,
            "status": "under_review",
            "appeal_reasoning": creator_reasoning,
            "original_decision": {
                "attribution": record["attribution"],
                "confidence": record["confidence"],
                "p_ai": record["p_ai"],
                "llm_score": record["llm_score"],
                "stylo_score": record["stylo_score"],
                "label_variant": record["label_variant"],
                "classified_at": record["created_at"],
            },
        },
    )

    record["status"] = "under_review"
    return record


# ---------------------------------------------------------------------------
# Audit log read (for GET /log)
# ---------------------------------------------------------------------------

def get_log(limit: int = 50) -> list[dict]:
    """Most recent audit entries, newest first, with payload parsed to JSON."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT id, event_type, content_id, timestamp, payload "
            "FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    entries = []
    for row in rows:
        entry = json.loads(row["payload"])
        entry["_event"] = row["event_type"]
        entry["_log_id"] = row["id"]
        entries.append(entry)
    return entries


def review_queue() -> list[dict]:
    """Submissions currently awaiting human review (status = under_review)."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT content_id, creator_id, attribution, confidence, "
            "label_variant, status, created_at FROM submissions "
            "WHERE status = 'under_review' ORDER BY created_at DESC",
        ).fetchall()
    return [dict(r) for r in rows]
