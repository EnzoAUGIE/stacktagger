"""``python -m stacktagger.data.make_dataset``: ``main()`` reads ``$STACKTAGGER_CONFIG``.

Runs on ``tmp_project`` so the real ``data/processed/`` is never written.
"""

from __future__ import annotations

import json

from stacktagger.data import make_dataset


def test_make_dataset_main_builds_the_artifacts_of_the_configured_project(tmp_project, monkeypatch):
    monkeypatch.setenv("STACKTAGGER_CONFIG", str(tmp_project.root / "configs" / "config.yaml"))
    monkeypatch.setenv("PYTHONHASHSEED", "0")  # main() overwrites it; restored after the test

    make_dataset.main()

    assert tmp_project.paths.dataset.exists()
    labels = json.loads(tmp_project.paths.labels.read_text(encoding="utf-8"))
    assert labels["labels"] == ["c#", ".net", "asp.net-mvc", "string", "c++"]
    splits = json.loads(tmp_project.paths.splits.read_text(encoding="utf-8"))
    assert len(splits["train"] + splits["val"] + splits["test"]) == 11
