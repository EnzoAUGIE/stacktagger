"""T26 measurement script: acceptance criterion and kept history (pure functions, no Docker).

Seams: ``evaluate_criterion(passes)`` and ``build_history(previous, first_run)``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from stacktagger.api.schemas import TITLE_MAX_LENGTH
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "measure_render.py"
    spec = importlib.util.spec_from_file_location("measure_render", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pass(anon: float = 350.0, peak: float = 450.0, **changes) -> dict:
    report = {
        "oom_killed": False,
        "oom_kill_events": 0,
        "running_at_the_end": True,
        "largest_batch": {"status": 200},
        "dense_batch": {"status": 200},
        "concurrent_batches": {"statuses": [200, 200]},
        "memory_anon_max_mib": anon,
        "memory_peak_mib": peak,
    }
    return report | changes


def test_criterion_met_with_one_peak_over_the_target(script):
    result = script.evaluate_criterion([_pass(), _pass(peak=500.0), _pass(peak=479.9)])
    assert result == {
        "passes_completed": 3,
        "passes_without_oom": 3,
        "passes_anon_below_target": 3,
        "passes_peak_below_target": 2,
        "met": True,
    }


@pytest.mark.parametrize(
    "failing",
    [
        [_pass(), _pass(), _pass(oom_killed=True)],
        [_pass(), _pass(), _pass(oom_kill_events=1)],
        [_pass(), _pass(), _pass(anon=400.0)],
        [_pass(), _pass(peak=480.0), _pass(peak=512.0)],
        [_pass(), _pass(), _pass(largest_batch={"status": "TimeoutError"})],
        [_pass(), _pass(), _pass(dense_batch={"status": "ConnectionError"})],
        [_pass(), _pass(), _pass(concurrent_batches={"statuses": [200, "ConnectionError"]})],
        [_pass(), _pass(), {"oom_killed": False, "running_at_the_end": False}],
        [_pass(), _pass()],
    ],
    ids=[
        "oom",
        "oom-event",
        "anon",
        "two-peaks",
        "batch-failed",
        "dense-failed",
        "concurrent-failed",
        "never-up",
        "two-passes",
    ],
)
def test_criterion_not_met(script, failing):
    assert script.evaluate_criterion(failing)["met"] is False


def _old_report(date: str, peaks: tuple[float, float]) -> dict:
    variants = {
        name: {
            "models": [name],
            "memory_peak_mib": peak,
            "predict_compare": {"client_ms": {"p50": peak * 2, "p95": 0.0}},
            "oom_killed": False,
        }
        for name, peak in zip(("three_models", "without_tfidf_linear"), peaks, strict=True)
    }
    return {"generated_at": date, "variants": variants}


def test_history_keeps_the_peaks_and_compare_latency_of_the_two_first_runs(script):
    first, second = _old_report("d1", (512.0, 491.1)), _old_report("d2", (512.0, 433.9))
    history = script.build_history(second, first)
    assert [run["generated_at"] for run in history["runs"]] == ["d1", "d2"]
    assert history["runs"][0]["variants"]["without_tfidf_linear"] == {
        "models": ["without_tfidf_linear"],
        "memory_peak_mib": 491.1,
        "predict_compare_client_p50_ms": 982.2,
        "oom_killed": False,
    }


def test_history_of_a_new_report_is_carried_over_unchanged(script):
    kept = {"runs": [{"generated_at": "d1", "variants": {}}]}
    assert script.build_history({"history": kept, "passes": []}, None) == kept


def test_history_is_never_silently_lost(script):
    with pytest.raises(ValueError, match="history"):
        script.build_history(None, None)


@pytest.mark.parametrize("kind", ["english_titles", "dense_titles"])
def test_measured_titles_are_long_valid_and_reproducible(script, kind):
    titles = getattr(script, kind)(20)
    assert titles == getattr(script, kind)(20)
    assert len(titles) == 20
    assert all(290 <= len(t) <= TITLE_MAX_LENGTH and t == t.strip() for t in titles)


def test_dense_titles_are_mostly_punctuation_and_english_ones_words(script):
    assert not any(c.isalnum() for c in "".join(script.dense_titles(5)))
    letters = "".join(script.english_titles(5)).replace(" ", "")
    assert letters.isalpha()


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:10000/health",
        "http://localhost:10000/health",
        "https://localhost/health",
    ],
)
def test_local_url_accepts_loopback(script, url):
    assert script.local_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/health",
        "http://127.0.0.1.evil.com/health",
        "http://localhost@evil.com/health",
        "file:///etc/passwd",
        "ftp://localhost/health",
        "//localhost/health",
        "",
    ],
)
def test_local_url_refuses_other_hosts_and_schemes(script, url):
    with pytest.raises(ValueError, match="URL refused"):
        script.local_url(url)


def test_post_titles_file_refuses_a_remote_host_before_any_request(script):
    with pytest.raises(ValueError, match="URL refused"):
        script.post_titles_file("http://example.com", ["a title"])


def test_path_under_accepts_a_path_inside_the_root(script, tmp_path):
    assert script.path_under(tmp_path / "sub" / "out.json", tmp_path) == (
        tmp_path.resolve() / "sub" / "out.json"
    )


def test_path_under_refuses_dotdot_and_absolute_escapes(script, tmp_path):
    root = tmp_path / "reports"
    root.mkdir()
    for outside in (root / ".." / "secret.json", tmp_path / "other.json", Path("/etc/passwd")):
        with pytest.raises(ValueError, match="Path refused"):
            script.path_under(outside, root)


def test_path_under_refuses_a_symlink_leading_outside(script, tmp_path):
    root = tmp_path / "reports"
    root.mkdir()
    (root / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Path refused"):
        script.path_under(root / "link" / "out.json", root)


def test_main_refuses_an_output_outside_reports(script, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        script.main(["--output", str(tmp_path / "out.json")])
    assert exit_info.value.code == 2
    assert "--output: Path refused" in capsys.readouterr().err
