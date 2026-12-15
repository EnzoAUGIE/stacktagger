"""Export the DistilBERT experiments of issue #8 to ``reports/distilbert_experiments.json`` (T15).

The 3 DistilBERT configurations tried on Val (mean ± std over the seeds, best seed, duration)
only live in a comment of GitHub issue #8. This module fetches that comment with ``gh`` and
**parses** it, with no rounding and no hand copy, into a versioned JSON read by ``report.py``.
The retained configuration must match the seeds mean of ``reports/val_metrics.json``;
otherwise nothing is written. ``python -m stacktagger.export_experiments``
(``make experiments-summary``, never run by ``make evaluate``: it needs ``gh`` and the network).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from datetime import UTC, datetime
from typing import Any

from stacktagger.config import load_config, setup_logging

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
EXPERIMENTS_ISSUE = 8
MAX_ISSUE_NUMBER = 10**9
CRITERION = "mean_val_micro_f1_over_seeds"
RETAINED_MARK = "(retenue)"
SEEDS_MODEL = "distilbert"
# Bounded quantifiers and a digit-run anchor keep the scan linear (no backtracking).
_N_SEEDS = re.compile(r"(?<!\d)(\d{1,4})\s{1,10}seeds")
_CRITERION_TEXT = re.compile(r"crit[èe]re[^.\n]*\.")
_NUMBER = re.compile(r"\d+(?:,\d+)?")


def _number(text: str) -> float:
    """French decimal (``0,6251``) to float."""
    return float(text.replace(",", "."))


def _cells(line: str) -> list[str]:
    return [cell.strip().replace("**", "").strip() for cell in line.strip().strip("|").split("|")]


def parse_experiments(body: str) -> dict[str, Any]:
    """Configurations of the comment table ``Config | Moyenne | Meilleure seed | Durée``.

    Raises:
        ValueError: no table, no number of seeds, or not exactly one retained configuration.
    """
    n_seeds = _N_SEEDS.search(body)
    criterion = _CRITERION_TEXT.search(body)
    rows = [_cells(line) for line in body.splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows[1:] if len(r) == 4 and not set("".join(r)) <= set("-: ")]
    if n_seeds is None or criterion is None or not rows:
        raise ValueError("comment without the experiments table, its seeds or its criterion")
    configs, decimals = [], set()
    for config, mean_std, best_seed, duration in rows:
        mean, std = _NUMBER.findall(mean_std)
        decimals.add(len(mean.split(",")[1]) if "," in mean else 0)
        configs.append(
            {
                "config": config.replace(RETAINED_MARK, "").strip(),
                "mean": _number(mean),
                "std": _number(std),
                "best_seed_val_micro_f1": _number(_NUMBER.findall(best_seed)[0]),
                "duration_s": _number(_NUMBER.findall(duration)[0]),
                "retained": RETAINED_MARK in config,
            }
        )
    if sum(c["retained"] for c in configs) != 1 or len(decimals) != 1:
        raise ValueError("the table must mark exactly one retained configuration")
    return {
        "criterion_text": criterion.group(0),
        "n_seeds": int(n_seeds.group(1)),
        "decimals": decimals.pop(),
        "configs": configs,
    }


def _issue_number(value: str | int) -> int:
    """A strictly positive integer issue number (argparse ``type``); nothing else reaches ``gh``."""
    text = str(value)
    if isinstance(value, bool) or not text.isascii() or not text.isdecimal():
        raise argparse.ArgumentTypeError(f"invalid issue number: {value!r}")
    number = int(text)
    if not 0 < number <= MAX_ISSUE_NUMBER:
        raise argparse.ArgumentTypeError(f"issue number out of range: {number}")
    return number


def fetch_comments(issue: int) -> list[dict[str, Any]]:
    """Comments of ``issue`` in the current repository (``gh api``, read only).

    The command is an argument list (no shell) and ``issue`` is validated as an integer.
    """
    issue = _issue_number(issue)
    done = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/issues/{issue}/comments"],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(done.stdout)


def _first_parsable(comments: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    for comment in comments:
        try:
            return comment, parse_experiments(comment.get("body") or "")
        except ValueError:
            continue
    raise ValueError("no comment holds the experiments table")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (``make experiments-summary``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--issue", type=_issue_number, default=EXPERIMENTS_ISSUE)
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config()
    try:
        comments = fetch_comments(args.issue)
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", None) or exc
        logger.error("gh could not read issue #%d (%s): nothing written", args.issue, stderr)
        return 1
    try:
        comment, parsed = _first_parsable(comments)
    except ValueError as exc:
        logger.error(
            "issue #%d: %s; %s not written", args.issue, exc, cfg.paths.distilbert_experiments
        )
        return 1
    val = json.loads(cfg.paths.val_metrics.read_text(encoding="utf-8"))
    seeds_mean = val["models"][SEEDS_MODEL]["seeds"]["mean"]
    retained = next(c for c in parsed["configs"] if c["retained"])
    if round(seeds_mean, parsed["decimals"]) != retained["mean"]:
        logger.error(
            "retained mean %s of issue #%d differs from the seeds mean %s of %s: not written",
            retained["mean"],
            args.issue,
            round(seeds_mean, parsed["decimals"]),
            cfg.paths.val_metrics.name,
        )
        return 1
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "issue": args.issue,
            "comment_url": comment.get("html_url"),
            "comment_created_at": comment.get("created_at"),
        },
        "criterion": CRITERION,
        **parsed,
    }
    path = cfg.paths.distilbert_experiments
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(
        "%d configurations of issue #%d written to %s", len(parsed["configs"]), args.issue, path
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
