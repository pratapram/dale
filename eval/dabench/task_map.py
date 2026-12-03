"""A map of every DABench task against the current catalog: what each task
needs, what (if anything) blocks it, and which bucket that puts it in.

Run:  uv run python -m eval.dabench.task_map
      uv run python -m eval.dabench.task_map --run runs/strict_v3.json --label v3
      uv run python -m eval.dabench.task_map --ids should-pass

Writes `reports/task_map.csv` (one row per task) and `reports/task_map.md`
(counts per bucket and per blocker) under the benchmark directory, which is
gitignored. `--ids BUCKET` prints that bucket's task ids comma-joined, ready
for `run_strict --tasks`. Each `--run` adds a column of outcome counts, so a
row shows whether a task improved across runs.

**What "needs" means and how far to trust it.** Needs are found by fixed
keyword rules over the question and constraints text, not by a model. That
makes the map deterministic and free to regenerate, and it also makes it
approximate: a question that says "average" without meaning a mean, or that
needs something it never names, is misread. Check a sample by hand before
relying on a bucket, and treat `unclear` as "read the question".
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from eval.dabench.source import BENCHMARK_DIR, Task, load_tasks

# --------------------------------------------------------------------------
# Needs: what a question asks for, and whether the current catalog covers it
# --------------------------------------------------------------------------

COVERED = "covered"
EXPENSIVE = "expensive"  # reachable, but only by a long chain of operations
MISSING = "missing"  # no operation can do it


@dataclass(frozen=True)
class Need:
    name: str
    status: str
    pattern: str
    why: str


#: Ordered: the first missing need found is reported as the blocker.
NEEDS: tuple[Need, ...] = (
    # --- missing: no operation does this ---------------------------------
    Need("machine learning", MISSING,
         r"regression|classif|train(ing)? (set|data)|test set|predict|machine learning|"
         r"random forest|k-?means|cluster|logistic|svm|decision tree|cross-validation|"
         r"mean squared error|\bmse\b|r-squared|\br2\b|accuracy of the model",
         "no model fitting"),
    Need("hypothesis test", MISSING,
         r"p-?value|t-?test|shapiro|normality|normally distributed|chi-?square|anova|"
         r"kolmogorov|hypothesis|significan|mann-whitney|wilcoxon|levene",
         "no test statistics or p-values"),
    Need("correlation", MISSING, r"correlat|pearson|spearman|kendall|covariance",
         "no correlation statistic"),
    Need("skew/kurtosis", MISSING, r"skew|kurtosis", "not an aggregate statistic yet"),
    Need("imputation", MISSING,
         r"imput|fill(ed|ing)? (in )?(the )?missing|fillna|replac\w* (the )?missing|"
         r"missing values? with",
         "no way to fill missing values"),
    Need("log/sqrt/abs", MISSING,
         r"\blog\b|logarithm|square root|\bsqrt\b|absolute value",
         "compute_field has no unary functions besides round"),
    Need("date/time parts", MISSING,
         r"datetime|timestamp|day of (the )?week|extract (the )?(year|month|day|hour)|"
         r"convert\w* .{0,30}to (a )?date",
         "no date parsing or date parts"),
    Need("string ops", MISSING,
         r"substring|split\w* .{0,20}(string|name|column)|regular expression|regex|"
         r"lower ?case|upper ?case|number of characters|string length|"
         r"extract\w* .{0,40}\bfrom\b",
         "no string functions"),
    Need("row shift", MISSING,
         r"previous (day|row|value|year|month|week)|percentage change|pct_change|"
         r"\blag\b|\bshift|cumulative|rolling",
         "no operation reads the previous row or a running total"),
    Need("column names", MISSING, r"which columns?|which column\(s\)",
         "an answer listing column names: describe returns the schema to the model, "
         "not as a handle"),
    Need("encoding", MISSING, r"one-?hot|label encod|dummy variable|\bencode",
         "no categorical encoding"),
    Need("mode", MISSING, r"\bmode\b|most (common|frequent)",
         "the most frequent value cannot be returned as a handle"),
    # --- expensive: reachable through a workaround -----------------------
    Need("z-score/IQR outliers", EXPENSIVE, r"z-?score|outlier|\biqr\b|interquartile",
         "a statistic joined back onto every row, then a filter"),
    Need("scaling", EXPENSIVE, r"normaliz|standardi[sz]|min-max|rescal",
         "min/max or mean/std joined back onto every row, then compute_field"),
    Need("binning", EXPENSIVE,
         r"\bbins?\b|binning|age group|categori[sz]e|into (\w+ )?(groups|categories)",
         "one filter per band, merged with join_lookup (task #6 took 27 calls)"),
    # --- covered: the current catalog does this directly ----------------
    Need("std/var", COVERED, r"standard deviation|\bstd\b|variance", "aggregate"),
    Need("median/quantile", COVERED, r"median|quantile|percentile|quartile", "aggregate"),
    Need("sum", COVERED, r"\bsum\b|\btotal\b", "aggregate"),
    Need("mean", COVERED, r"\bmean\b|\baverage\b", "aggregate"),
    Need("min/max", COVERED, r"\bmax|\bmin|highest|lowest|largest|smallest", "aggregate"),
    Need("count", COVERED, r"\bcount\b|number of|how many", "aggregate or row count"),
    Need("missing values", COVERED, r"missing|null|\bnan\b", "null_rate or a null filter"),
    Need("group by", COVERED, r"\bper\b|\beach\b|group", "aggregate group_by"),
    Need("rounding", COVERED, r"\bround", "compute_field round"),
)

_COMPILED = tuple((need, re.compile(need.pattern)) for need in NEEDS)

BUCKET_ORDER = ("should-pass", "expensive", "blocked", "unclear")


def needs_of(task: Task) -> list[Need]:
    text = f"{task.question}\n{task.constraints}".lower()
    return [need for need, pattern in _COMPILED if pattern.search(text)]


def bucket_of(needs: list[Need]) -> tuple[str, str]:
    """(bucket, blocker). The blocker is the first missing need, else the first
    expensive one, in NEEDS order."""
    missing = [n for n in needs if n.status == MISSING]
    if missing:
        return "blocked", missing[0].name
    expensive = [n for n in needs if n.status == EXPENSIVE]
    if expensive:
        return "expensive", expensive[0].name
    if needs:
        return "should-pass", ""
    return "unclear", ""


# --------------------------------------------------------------------------
# Run results
# --------------------------------------------------------------------------


def outcomes_by_task(path: Path) -> dict[int, str]:
    """'correct 2, declined 1' per task, from a run_strict output file."""
    counts: dict[int, Counter] = {}
    for record in json.loads(path.read_text()):
        counts.setdefault(record["task_id"], Counter())[record["outcome"]] += 1
    return {
        task_id: ", ".join(f"{outcome} {n}" for outcome, n in sorted(c.items()))
        for task_id, c in counts.items()
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def build_rows(tasks: list[Task], runs: list[tuple[str, dict[int, str]]]) -> list[dict]:
    rows = []
    for task in sorted(tasks, key=lambda t: t.id):
        needs = needs_of(task)
        bucket, blocker = bucket_of(needs)
        row = {
            "task": f"#{task.id}",
            "level": task.level,
            "concepts": "; ".join(task.concepts),
            "answer_fields": len(task.answers),
            "bucket": bucket,
            "blocker": blocker,
            "needs": "; ".join(n.name for n in needs),
            "question": " ".join(task.question.split())[:160],
        }
        for label, outcomes in runs:
            row[label] = outcomes.get(task.id, "not run")
        rows.append(row)
    return rows


def summary_markdown(rows: list[dict]) -> str:
    buckets = Counter(r["bucket"] for r in rows)
    blockers = Counter(r["blocker"] for r in rows if r["bucket"] in ("blocked", "expensive"))
    why = {n.name: n.why for n in NEEDS}
    lines = [
        "# DABench task map",
        "",
        f"{len(rows)} tasks. Needs come from keyword rules over the question text: approximate.",
        "",
        "| bucket | tasks | meaning |",
        "|---|---:|---|",
    ]
    meaning = {
        "should-pass": "every need found is covered by the current catalog",
        "expensive": "covered only by a long chain of operations",
        "blocked": "needs something no operation does",
        "unclear": "no rule matched; read the question",
    }
    for b in BUCKET_ORDER:
        lines.append(f"| {b} | {buckets.get(b, 0)} | {meaning[b]} |")
    lines += ["", "| blocker | tasks | why |", "|---|---:|---|"]
    for name, n in blockers.most_common():
        lines.append(f"| {name} | {n} | {why[name]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.dabench.task_map")
    parser.add_argument("--run", action="append", default=[], type=Path, metavar="PATH",
                        help="a run_strict output file; repeatable")
    parser.add_argument("--label", action="append", default=[], metavar="NAME",
                        help="column name for each --run, in order (default: the file name)")
    parser.add_argument("--out", type=Path, default=BENCHMARK_DIR / "reports",
                        help="directory for task_map.csv and task_map.md")
    parser.add_argument("--ids", choices=BUCKET_ORDER, default=None,
                        help="print this bucket's task ids comma-joined, and nothing else")
    args = parser.parse_args()

    labels = args.label + [p.stem for p in args.run[len(args.label):]]
    runs = [(label, outcomes_by_task(path)) for label, path in zip(labels, args.run)]
    rows = build_rows(load_tasks(), runs)

    if args.ids:
        print(",".join(r["task"].lstrip("#") for r in rows if r["bucket"] == args.ids))
        return

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "task_map.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summary_markdown(rows)
    (args.out / "task_map.md").write_text(summary)
    print(summary)
    print(f"Wrote {args.out / 'task_map.csv'} and {args.out / 'task_map.md'}")


if __name__ == "__main__":
    main()
