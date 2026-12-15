#!/usr/bin/env python3
"""Create GitHub labels, milestones and one issue per ticket from docs/TICKETS.md.

Usage (from the repo root, after `gh auth login`):
    python3 scripts/create_issues.py --dry-run
    python3 scripts/create_issues.py

Idempotent: existing labels are updated, existing milestones and issues (same title) are skipped.
Compatible with Python >= 3.8, no third-party dependency.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TICKETS = Path(__file__).resolve().parent.parent / "docs" / "TICKETS.md"
# The title stops at the first " · MUST|SHOULD|COULD" (tempered token): no lazy backtracking.
HEADER = re.compile(
    r"^### (T\d{2}) — ((?:(?! · (?:MUST|SHOULD|COULD)).)+) · (MUST|SHOULD|COULD)(?: · (.+))?$"
)

LABELS = {
    "priority:must": ("b60205", "Indispensable au PoC"),
    "priority:should": ("fbca04", "Fortement souhaité"),
    "priority:could": ("0e8a16", "Stretch goal"),
    "lot:A": ("1d76db", "Données"),
    "lot:B": ("1d76db", "Modèles classiques"),
    "lot:C": ("1d76db", "Deep Learning"),
    "lot:D": ("1d76db", "Serving"),
    "lot:E": ("1d76db", "Qualité / CI"),
    "lot:F": ("1d76db", "Docs / analyses"),
    "role:architecte": ("5319e7", ""),
    "role:testeur": ("5319e7", ""),
    "role:relecteur": ("5319e7", ""),
}
MILESTONES = {"MUST": "PoC v1", "SHOULD": "PoC v1", "COULD": "Stretch"}


def parse_tickets(text):
    tickets, current = [], None
    for line in text.splitlines():
        m = HEADER.match(line.strip())
        if m:
            current = {
                "id": m.group(1),
                "title": m.group(2).strip(),
                "prio": m.group(3),
                "meta": m.group(4) or "",
                "body": [],
            }
            tickets.append(current)
        elif line.startswith("## ") or line.startswith("### "):
            current = None
        elif current is not None:
            current["body"].append(line)
    for t in tickets:
        labels = ["priority:" + t["prio"].lower()]
        lot = re.search(r"lot ([A-F])", t["meta"])
        if lot:
            labels.append("lot:" + lot.group(1))
        for role in ("architecte", "testeur", "relecteur"):
            if role in t["meta"]:
                labels.append("role:" + role)
        t["labels"] = labels
        t["full_title"] = "[{}] {}".format(t["id"], t["title"])
        t["body"] = (
            "\n".join(t["body"]).strip()
            + "\n\n---\nRéférences : `docs/PRD.md`, `docs/TICKETS.md` ({}), `CLAUDE.md`.".format(t["id"])
        )
    return tickets


def gh(args, dry):
    if dry:
        print("  $ gh " + " ".join(a if " " not in a else repr(a) for a in args[:6]) + (" …" if len(args) > 6 else ""))
        return ""
    res = subprocess.run(["gh"] + args, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit("Erreur gh {} :\n{}".format(" ".join(args[:3]), res.stderr))
    return res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    tickets = parse_tickets(TICKETS.read_text(encoding="utf-8"))
    if len(tickets) != 21:
        sys.exit("Attendu 21 tickets (T00–T20), trouvé {}".format(len(tickets)))
    print("{} tickets lus dans {}".format(len(tickets), TICKETS))

    print("Labels…")
    for name, (color, desc) in LABELS.items():
        gh(["label", "create", name, "--color", color, "--description", desc, "--force"], a.dry_run)

    print("Milestones…")
    existing_ms = set()
    if not a.dry_run:
        existing_ms = {m["title"] for m in json.loads(gh(["api", "repos/{owner}/{repo}/milestones?state=all"], False))}
    for title in sorted(set(MILESTONES.values())):
        if title not in existing_ms:
            gh(["api", "repos/{owner}/{repo}/milestones", "-f", "title=" + title], a.dry_run)

    print("Issues…")
    existing = set()
    if not a.dry_run:
        out = gh(["issue", "list", "--state", "all", "--limit", "200", "--json", "title"], False)
        existing = {i["title"] for i in json.loads(out)}
    created = 0
    for t in tickets:
        if t["full_title"] in existing:
            print("  = existe déjà : " + t["full_title"])
            continue
        args = ["issue", "create", "--title", t["full_title"], "--body", t["body"],
                "--milestone", MILESTONES[t["prio"]]]
        for lab in t["labels"]:
            args += ["--label", lab]
        print("  + {}  {}".format(t["full_title"], t["labels"]))
        gh(args, a.dry_run)
        created += 1
    print("Terminé : {} issue(s) {}.".format(created, "à créer" if a.dry_run else "créée(s)"))


if __name__ == "__main__":
    main()
