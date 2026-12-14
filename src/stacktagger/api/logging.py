"""Structured JSON logs of the API, one line per record (standard library only)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

EXTRA_FIELDS = (
    "event",
    "path",
    "method",
    "status_code",
    "duration_ms",
    "model",
    "latency_ms",
    "tags",
    "title",
    "n_titles",
    "source",
)
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error")
UVICORN_ACCESS_LOGGER = "uvicorn.access"


class JsonFormatter(logging.Formatter):
    """``{"ts", "level", "logger", "message", ...}`` plus the known ``extra`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in EXTRA_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_json_logging(level: str = "INFO") -> None:
    """Send the root logger to stderr as JSON lines; calling it again only updates the level.

    The uvicorn server loggers lose any handler of their own (e.g. uvicorn's default text
    config) and propagate to the root JSON handler, so the server lines are JSON too. The uvicorn
    access logger is silenced for good (no handler, no propagation, disabled): the middleware
    already emits one ``request`` event per HTTP request, and uvicorn only writes access lines
    when that logger ``hasHandlers()``.
    """
    for name in UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    access_logger = logging.getLogger(UVICORN_ACCESS_LOGGER)
    access_logger.handlers.clear()
    access_logger.propagate = False
    access_logger.disabled = True
    root = logging.getLogger()
    root.setLevel(level)
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
