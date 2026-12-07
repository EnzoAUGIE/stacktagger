"""Device selection must work without torch installed."""

from __future__ import annotations

import sys

from stacktagger.device import get_device


def test_explicit_device_is_returned_unchanged():
    assert get_device("cpu") == "cpu"
    assert get_device("mps") == "mps"


def test_auto_falls_back_to_cpu_when_torch_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    assert get_device("auto") == "cpu"
