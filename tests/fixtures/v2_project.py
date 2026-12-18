"""Builders of a self-contained v1 + v2 project under ``tmp_path`` (T28 tests).

``build_v2_project`` writes the real ``configs/config_v2.yaml`` next to the (top_k=5) v1 config
of ``tmp_project``, builds the v1 data from the mini CSV, and writes a generated recent CSV with
labelled questions and Negatives (questions without any tag of the v1 label space).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from stacktagger.config import Config, load_config
from stacktagger.data.load import load_labels
from stacktagger.data.make_dataset import build_dataset

REAL_CONFIG_V2 = Path(__file__).resolve().parents[2] / "configs" / "config_v2.yaml"
N_LABELLED = 40
N_NEGATIVES = 30


def recent_csv_text(
    labels: list[str],
    n_labelled: int,
    n_negatives: int,
    negative_keyword: str | None = None,
    n_used_labels: int | None = None,
) -> str:
    """Semicolon CSV: ``n_labelled`` questions with 1 or 2 label tags, then ``n_negatives``.

    Labelled question ``i`` carries ``labels[i % k]`` and, every third one, ``labels[(i+1) % k]``;
    each used label therefore has many positives. Negatives only carry tags outside ``labels``; with
    ``negative_keyword`` the title of every even Negative contains that word (so that a keyword
    model predicts a label on it).
    """
    labels = labels[:n_used_labels]  # labels beyond that have no recent question
    k = len(labels)
    rows = ["question;tag1;tag2;tag3;tag4;tag5"]
    for i in range(n_labelled):
        tags = [labels[i % k]] + ([labels[(i + 1) % k]] if i % 3 == 0 else [])
        rows.append(f"recent labelled question {i};{';'.join(tags + [''] * (5 - len(tags)))}")
    for i in range(n_negatives):
        word = f" {negative_keyword}" if negative_keyword and i % 2 == 0 else ""
        rows.append(f"recent novel{word} question {i};zzz-novel;;;;")
    return "\n".join(rows) + "\n"


def build_v2_project(
    tmp_project: Config,
    *,
    n_labelled: int = N_LABELLED,
    n_negatives: int = N_NEGATIVES,
    negative_keyword: str | None = None,
    n_used_labels: int | None = None,
) -> Config:
    """Return the v2 config of ``tmp_project`` after building v1 data and the recent CSV."""
    root = tmp_project.root
    shutil.copy(REAL_CONFIG_V2, root / "configs" / "config_v2.yaml")
    build_dataset(tmp_project)
    labels = load_labels(tmp_project)
    csv = tmp_project.paths.recent_csv
    csv.parent.mkdir(parents=True, exist_ok=True)
    csv.write_bytes(
        b"\xef\xbb\xbf"
        + recent_csv_text(labels, n_labelled, n_negatives, negative_keyword, n_used_labels).encode(
            "utf-8"
        )
    )
    return load_config(root / "configs" / "config_v2.yaml")
