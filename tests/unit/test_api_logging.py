"""T10 structured JSON logs (seam: ``JsonFormatter`` and ``configure_json_logging``)."""

from __future__ import annotations

import io
import json
import logging
import logging.config
import sys

import pytest
import uvicorn

from stacktagger.api import logging as api_logging
from stacktagger.api.logging import UVICORN_LOGGERS, JsonFormatter, configure_json_logging


def _record(**extra) -> logging.LogRecord:
    record = logging.LogRecord("stacktagger.api", logging.INFO, __file__, 1, "prediction", (), None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_a_record_with_extra_fields_is_one_json_line():
    line = JsonFormatter().format(
        _record(event="prediction", model="tfidf_linear", latency_ms=1.25, tags=["c#", ".net"])
    )
    assert "\n" not in line
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "stacktagger.api"
    assert payload["message"] == "prediction"
    assert payload["event"] == "prediction"
    assert payload["model"] == "tfidf_linear"
    assert payload["latency_ms"] == 1.25
    assert payload["tags"] == ["c#", ".net"]
    assert "ts" in payload


def test_fields_absent_from_the_record_are_not_emitted():
    payload = json.loads(JsonFormatter().format(_record()))
    assert "model" not in payload
    assert "status_code" not in payload


def test_exceptions_are_serialised_in_the_json_line():
    try:
        raise ValueError("boom")
    except ValueError:
        record = _record()
        record.exc_info = sys.exc_info()
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in payload["exc_info"]


@pytest.fixture
def restore_root_logger():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    root.handlers[:] = handlers
    root.setLevel(level)


def test_configure_json_logging_twice_installs_a_single_handler(restore_root_logger):
    configure_json_logging("INFO")
    configure_json_logging("DEBUG")
    json_handlers = [
        h for h in restore_root_logger.handlers if isinstance(h.formatter, JsonFormatter)
    ]
    assert len(json_handlers) == 1
    assert restore_root_logger.level == logging.DEBUG


def test_configured_logging_writes_json_lines(restore_root_logger, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(api_logging.sys, "stderr", stream)
    configure_json_logging("INFO")
    logging.getLogger("stacktagger.test").info("hello", extra={"path": "/health"})
    payload = json.loads(stream.getvalue().strip().splitlines()[-1])
    assert payload["message"] == "hello"
    assert payload["path"] == "/health"


@pytest.fixture
def restore_uvicorn_loggers(restore_root_logger):
    saved = {
        name: (list(logging.getLogger(name).handlers), logging.getLogger(name).propagate)
        for name in UVICORN_LOGGERS
    }
    yield
    for name, (handlers, propagate) in saved.items():
        logging.getLogger(name).handlers[:] = handlers
        logging.getLogger(name).propagate = propagate


def test_uvicorn_loggers_emit_json_even_after_uvicorn_default_config(
    restore_uvicorn_loggers, monkeypatch
):
    logging.config.dictConfig(uvicorn.config.LOGGING_CONFIG)  # text handlers, no propagation
    stream = io.StringIO()
    monkeypatch.setattr(api_logging.sys, "stderr", stream)

    configure_json_logging("INFO")
    logging.getLogger("uvicorn.error").info("Application startup complete.")

    [line] = stream.getvalue().strip().splitlines()
    payload = json.loads(line)
    assert payload["logger"] == "uvicorn.error"
    assert payload["message"] == "Application startup complete."
