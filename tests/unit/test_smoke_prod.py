"""Smoke test of the deployed API (T29.2): fake opener, fake clock, fake sleep, no network."""

from __future__ import annotations

import ast
import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from stacktagger import smoke_prod
from stacktagger.smoke_prod import SmokeResult, check_predict, main, wait_healthy

BASE = "https://example.test"
TITLE = "How do I merge two dictionaries in Python?"
HEALTH_OK = {
    "status": "ok",
    "default_model": "minilm_linear",
    "models_loaded": ["minilm_linear", "naive"],
    "models_unavailable": {},
    "similarity_available": True,
}


def _tags(*names: str, scores: tuple[float, ...] = (0.9, 0.5, 0.4, 0.3, 0.2)) -> list[dict]:
    return [
        {"tag": n, "score": s, "above_threshold": s > 0.5}
        for n, s in zip(names, scores, strict=True)
    ]


PREDICT_OK = {
    "model": "minilm_linear",
    "tags": _tags("python", "c#", "ruby", "django", "php"),
    "latency_ms": 9.0,
}


class FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _json(status: int, payload: Any) -> FakeResponse:
    return FakeResponse(status, json.dumps(payload).encode())


class FakeOpener:
    """Plays a script of responses or exceptions, one per call; the last one repeats."""

    def __init__(self, *script: FakeResponse | Exception) -> None:
        self.script = list(script)
        self.calls: list[Any] = []

    def __call__(self, request: Any, timeout: float) -> FakeResponse:
        self.calls.append((request, timeout))
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _wait(opener: FakeOpener, budget_s: float = 180.0) -> tuple[SmokeResult, FakeTime]:
    fake = FakeTime()
    result = wait_healthy(
        BASE,
        budget_s=budget_s,
        interval_s=10.0,
        request_timeout_s=30.0,
        opener=opener,
        clock=fake.clock,
        sleep=fake.sleep,
    )
    return result, fake


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(BASE, code, "x", None, io.BytesIO(b""))  # type: ignore[arg-type]


# --- /health ------------------------------------------------------------------------------------


def test_wake_up_503_503_then_ok_succeeds():
    opener = FakeOpener(_http_error(503), FakeResponse(503, b""), _json(200, HEALTH_OK))
    result, fake = _wait(opener)
    assert result.ok and result.default_model == "minilm_linear"
    assert fake.sleeps == [10.0, 10.0]
    assert opener.calls[0][0].full_url == f"{BASE}/health"


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timed out"),
        TimeoutError("timed out"),
        urllib.error.URLError("refused"),
        ConnectionResetError("reset"),
        _http_error(502),
        _http_error(504),
    ],
)
def test_transient_failures_are_retried(failure):
    result, fake = _wait(FakeOpener(failure, _json(200, HEALTH_OK)))
    assert result.ok and fake.sleeps == [10.0]


def test_budget_exceeded_fails_at_the_health_step():
    result, fake = _wait(FakeOpener(_http_error(503)), budget_s=180.0)
    assert (result.ok, result.step) == (False, "health")
    assert "180 s" in result.detail and "503" in result.detail
    assert sum(fake.sleeps) <= 180.0


def test_persistent_degraded_status_fails():
    result, _ = _wait(FakeOpener(_json(200, {**HEALTH_OK, "status": "degraded"})))
    assert not result.ok and "degraded" in result.detail


@pytest.mark.parametrize(
    ("response", "fragment"),
    [
        (_json(500, {}), "HTTP 500"),
        (FakeResponse(200, b"<html>"), "invalide"),
        (_json(200, {"status": "ok"}), "invalide"),
        (_json(200, [1]), "invalide"),
        (_json(200, {**HEALTH_OK, "status": "weird"}), "inattendu"),
        (_json(200, {**HEALTH_OK, "models_loaded": ["naive"]}), "non chargé"),
        (_json(200, {**HEALTH_OK, "models_loaded": "minilm_linear"}), "non chargé"),
        (_json(200, {**HEALTH_OK, "similarity_available": "yes"}), "booléen"),
    ],
)
def test_incorrect_health_fails_without_retry(response, fragment):
    opener = FakeOpener(response)
    result, fake = _wait(opener)
    assert not result.ok and result.step == "health" and fragment in result.detail
    assert fake.sleeps == [] and len(opener.calls) == 1


# --- /predict -----------------------------------------------------------------------------------


def _predict(opener: FakeOpener, expected: str = "python") -> SmokeResult:
    return check_predict(
        BASE, TITLE, expected, default_model="minilm_linear", request_timeout_s=60.0, opener=opener
    )


def test_correct_predict_succeeds_and_posts_the_title():
    opener = FakeOpener(_json(200, PREDICT_OK))
    assert _predict(opener).ok
    request, timeout = opener.calls[0]
    assert request.full_url == f"{BASE}/predict" and timeout == 60.0
    assert json.loads(request.data) == {"title": TITLE, "top_k": 5}


def test_expected_tag_in_the_top_three_but_not_first_is_accepted():
    payload = {**PREDICT_OK, "tags": _tags("c#", "ruby", "python", "django", "php")}
    assert _predict(FakeOpener(_json(200, payload))).ok


@pytest.mark.parametrize(
    ("response", "fragment"),
    [
        (_json(200, {**PREDICT_OK, "tags": _tags("c#", "ruby", "php", "python", "java")}), "top 3"),
        (_json(200, {**PREDICT_OK, "model": "naive"}), "naive"),
        (
            _json(
                200,
                {
                    **PREDICT_OK,
                    "tags": _tags(
                        "python", "c#", "ruby", "django", "php", scores=(0.2, 0.9, 0.4, 0.3, 0.1)
                    ),
                },
            ),
            "triés",
        ),
        (FakeResponse(200, b"not json"), "invalide"),
        (_json(200, {"model": "minilm_linear"}), "invalide"),
        (_json(500, {}), "HTTP 500"),
        (_json(200, {**PREDICT_OK, "tags": PREDICT_OK["tags"][:3]}), "5 tags"),
        (_json(200, {**PREDICT_OK, "tags": "python"}), "5 tags"),
        (_json(200, {**PREDICT_OK, "tags": [1, 2, 3, 4, 5]}), "entrée"),
        (
            _json(
                200,
                {
                    **PREDICT_OK,
                    "tags": _tags("python", "a", "b", "c", "d", scores=(1.5, 0.5, 0.4, 0.3, 0.2)),
                },
            ),
            "[0, 1]",
        ),
        (
            _json(
                200,
                {
                    **PREDICT_OK,
                    "tags": _tags("python", "a", "b", "c", "d", scores=(True, 0.5, 0.4, 0.3, 0.2)),
                },
            ),
            "[0, 1]",
        ),
        (
            _json(
                200,
                {**PREDICT_OK, "tags": [{**t, "above_threshold": 1} for t in PREDICT_OK["tags"]]},
            ),
            "booléen",
        ),
        (urllib.error.URLError("down"), "appel impossible"),
    ],
)
def test_incorrect_predict_fails(response, fragment):
    result = _predict(FakeOpener(response))
    assert not result.ok and result.step == "predict" and fragment in result.detail


# --- main ---------------------------------------------------------------------------------------

ARGS = ["--base-url", f"{BASE}/", "--title", TITLE, "--expect-tag", "python", "--wake-budget", "20"]


def _install(monkeypatch, health: SmokeResult, predict: SmokeResult | None = None):
    seen: dict[str, Any] = {}

    def fake_wait(base_url: str, **kwargs: Any) -> SmokeResult:
        seen["wait"] = (base_url, kwargs)
        return health

    def fake_predict(base_url: str, title: str, tag: str, **kwargs: Any) -> SmokeResult:
        seen["predict"] = (base_url, title, tag, kwargs)
        assert predict is not None
        return predict

    monkeypatch.setattr(smoke_prod, "wait_healthy", fake_wait)
    monkeypatch.setattr(smoke_prod, "check_predict", fake_predict)
    return seen


def test_main_returns_0_when_everything_is_correct(monkeypatch, capsys):
    seen = _install(
        monkeypatch,
        SmokeResult(True, "health", "ok", "minilm_linear"),
        SmokeResult(True, "predict", "ok"),
    )
    assert main(ARGS) == 0
    assert capsys.readouterr().out == ""
    base_url, kwargs = seen["wait"]
    assert base_url == BASE and kwargs["budget_s"] == 20.0
    assert seen["predict"][:3] == (BASE, TITLE, "python")
    assert seen["predict"][3]["default_model"] == "minilm_linear"


def test_main_returns_1_with_an_annotation_when_health_fails(monkeypatch, capsys):
    seen = _install(monkeypatch, SmokeResult(False, "health", "pas prêt"))
    assert main(ARGS) == 1
    assert capsys.readouterr().out == "::error::health : pas prêt\n"
    assert "predict" not in seen


def test_main_returns_1_with_an_annotation_when_predict_fails(monkeypatch, capsys):
    _install(
        monkeypatch,
        SmokeResult(True, "health", "ok", "minilm_linear"),
        SmokeResult(False, "predict", "HTTP 500"),
    )
    assert main(ARGS) == 1
    assert capsys.readouterr().out == "::error::predict : HTTP 500\n"


def test_main_requires_the_base_url():
    with pytest.raises(SystemExit):
        main(["--title", TITLE, "--expect-tag", "python"])


def test_main_default_wake_budget_is_180_seconds(monkeypatch):
    seen = _install(monkeypatch, SmokeResult(False, "health", "x"))
    main(ARGS[:6])
    assert seen["wait"][1]["budget_s"] == 180.0


# --- purity -------------------------------------------------------------------------------------


def test_module_imports_only_the_standard_library_and_hardcodes_no_url():
    path = Path(smoke_prod.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add((node.module or "").split(".")[0])
    assert roots <= set(sys.stdlib_module_names)
    assert "onrender" not in path.read_text(encoding="utf-8")


def test_annotation_escapes_percent_and_line_breaks(monkeypatch, capsys):
    _install(monkeypatch, SmokeResult(False, "predict", "100%\nligne 2\r"))
    assert main(ARGS) == 1
    assert capsys.readouterr().out == "::error::predict : 100%25%0Aligne 2%0D\n"
