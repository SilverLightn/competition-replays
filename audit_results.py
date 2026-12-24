"""Audit committed benchmark tables without downloading datasets or training models.

This audit checks arithmetic, counts and score invariants. It does not rerun
ARC search or validate Santa polygons; use the full solver entry points for those.
"""
from __future__ import annotations

import csv
from io import StringIO
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_flag(value):
    require(value in ("True", "False"), f"Invalid boolean: {value!r}")
    return value == "True"


def audit_arc(csv_text, summary):
    rows = list(csv.DictReader(StringIO(csv_text)))
    ids = [row["task"] for row in rows]
    require(len(rows) == 400 == summary["evaluated_tasks"], "ARC task count")
    require(len(set(ids)) == len(ids), "Duplicate ARC task")
    require(all(re.fullmatch(r"[0-9a-f]{8}", task) for task in ids), "Invalid ARC ID")
    queries = sum(int(row["test_grids"]) for row in rows)
    require(all(int(row["test_grids"]) >= 1 for row in rows), "Empty ARC query set")
    totals = {}
    fallback = {}
    for model in ("geometry", "extended"):
        one = [parse_flag(row[f"{model}_top1"]) for row in rows]
        two = [parse_flag(row[f"{model}_top2"]) for row in rows]
        require(all(not a or b for a, b in zip(one, two)), f"{model} top-2 < top-1")
        for score, flags in (("top1", one), ("top2", two)):
            key = f"{model}_{score}"
            totals[key] = sum(flags)
            require(totals[key] == summary[key], f"{key} summary mismatch")
        fallback[model] = sum(row[f"{model}_programs"] == "fallback_identity" for row in rows)
    extended_only = [row["task"] for row in rows
                     if parse_flag(row["extended_top2"]) and not parse_flag(row["geometry_top2"])]
    geometry_only = [row["task"] for row in rows
                     if parse_flag(row["geometry_top2"]) and not parse_flag(row["extended_top2"])]
    return {"tasks": len(rows), "query_grids": queries, **totals,
            "fallback_tasks": fallback, "extended_only": extended_only,
            "geometry_only": geometry_only}


def audit_santa(csv_text, summary):
    rows = list(csv.DictReader(StringIO(csv_text)))
    counts = [int(row["n"]) for row in rows]
    require(counts == list(range(1, 201)), "Santa groups must be 1..200, exactly once")
    scores = {"grid": [], "lattice": []}
    sides = {"grid": [], "lattice": []}
    for row, count in zip(rows, counts):
        for method in scores:
            side, score = float(row[f"{method}_side"]), float(row[f"{method}_score"])
            require(math.isfinite(side) and side > 0, f"Invalid side, group {count}")
            require(math.isfinite(score) and score > 0, f"Invalid score, group {count}")
            require(math.isclose(side**2/count, score, rel_tol=0, abs_tol=1e-8),
                    f"Score does not match side^2/n in group {count}")
            scores[method].append(score)
            sides[method].append(side)
        require(sides["lattice"][-1] <= sides["grid"][-1] + 1e-8,
                f"Lattice is worse than grid, group {count}")
    totals = {method: math.fsum(values) for method, values in scores.items()}
    improvements = [1-b/a for a, b in zip(scores["grid"], scores["lattice"])]
    improved = sum(b + 1e-8 < a for a, b in zip(sides["grid"], sides["lattice"]))
    require(summary["validated_groups"] == len(rows), "Santa group count mismatch")
    require(summary["validated_trees"] == sum(counts), "Santa tree count mismatch")
    require(summary["improved_groups"] == improved, "Santa improved group count mismatch")
    for method, total in totals.items():
        require(math.isclose(total, summary[f"{method}_total"], rel_tol=0, abs_tol=3e-8),
                f"{method} total mismatch")
    aggregate = 100*(1-totals["lattice"]/totals["grid"])
    require(math.isclose(aggregate, summary["improvement_pct"], rel_tol=0, abs_tol=5.1e-5),
            "Santa improvement percentage mismatch")
    worst, best = min(improvements), max(improvements)
    return {"groups": len(rows), "trees": sum(counts), "improved_groups": improved,
            "grid_total": round(totals["grid"], 8),
            "lattice_total": round(totals["lattice"], 8),
            "aggregate_improvement_pct": round(aggregate, 4),
            "min_group_improvement_pct": round(100*worst, 4),
            "max_group_improvement_pct": round(100*best, 4)}


def main():
    report = {}
    for name, csvname, audit in (
        ("arc_2024", "tasks.csv", audit_arc),
        ("santa_2025", "metrics.csv", audit_santa),
    ):
        result_dir = ROOT / name / "results"
        report[name] = audit((result_dir / csvname).read_text(),
                             json.loads((result_dir / "summary.json").read_text()))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
