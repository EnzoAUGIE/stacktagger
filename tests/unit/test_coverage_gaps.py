"""Branches not reached elsewhere: ``auto`` device with torch present, config validators."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from stacktagger.config import load_config
from stacktagger.device import get_device


def _fake_torch(*, cuda: bool, mps: bool) -> SimpleNamespace:
    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=cuda, mps=mps))
    assert get_device("auto") == expected


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("labels", "top_k", 0, "labels.top_k must be >= 1"),
        ("split", "test", 0.5, "split ratios must sum to 1"),
        ("thresholds", "grid_start", 0.99, "grid_start must be < grid_stop"),
        ("thresholds", "grid_step", 0.0, "grid_step must be > 0"),
    ],
)
def test_invalid_config_values_are_rejected_with_an_explicit_message(
    tmp_project, section, key, value, message
):
    path = tmp_project.root / "configs" / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw[section][key] = value
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        load_config(path)
