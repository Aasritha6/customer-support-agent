"""Structured (JSON) observability.

Every agent invocation, KB retrieval, guardrail check, and handover event is
recorded as a `TraceEvent` (models.schemas) carrying a `trace_id` equal to
the conversation_id. That single field is what lets `GET
/conversations/{id}/trace` (or `grep trace_id data/trace_log.jsonl`)
reconstruct one conversation's full timeline across every agent it touched.

Events are: (a) emitted to stdout as JSON via the standard `logging` module
(so they show up in any log aggregator with zero extra config), and (b)
appended to `data/trace_log.jsonl` so the API can serve them back without a
database. Swap point for production: point `TraceLogger._sink` at
Langfuse/LangSmith/Phoenix instead of (or in addition to) the JSONL file —
nothing else in the codebase needs to change since agents only ever call
`trace_logger.log(...)`.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path

from models.schemas import TraceEvent

LOG_DIR = Path(__file__).parent.parent / "data"
LOG_DIR.mkdir(exist_ok=True)
TRACE_FILE = LOG_DIR / "trace_log.jsonl"

_lock = threading.Lock()


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "trace_id"):
            payload["trace_id"] = record.trace_id
        if hasattr(record, "detail"):
            payload["detail"] = record.detail
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("support")
    if root.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level)


configure_logging()
_logger = logging.getLogger("support.trace")


class TraceLogger:
    """Append-only structured event log keyed by conversation trace_id."""

    def log(self, trace_id: str, event_type: str, agent: str | None = None, **detail) -> TraceEvent:
        event = TraceEvent(trace_id=trace_id, event_type=event_type, agent=agent, detail=detail)
        _logger.info(
            event_type,
            extra={"trace_id": trace_id, "detail": {"agent": agent, **detail}},
        )
        with _lock:
            with TRACE_FILE.open("a") as f:
                f.write(event.model_dump_json() + "\n")
        return event

    def get_events(self, trace_id: str) -> list[dict]:
        if not TRACE_FILE.exists():
            return []
        events = []
        with TRACE_FILE.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("trace_id") == trace_id:
                    events.append(record)
        return events


trace_logger = TraceLogger()
