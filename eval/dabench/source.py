"""Immutable benchmark inputs: official questions, labels, and tables.

Source records are never rewritten. `Task` carries the original question,
constraints, answer format, id, and filename verbatim; anything this evaluation
derives lives in a separate annotation record that *references* a task id
rather than editing one. The design document is explicit about this
(`Immutable inputs`), and the reason is that a benchmark you have quietly
normalized is no longer an external benchmark.

Task ids are sparse. The 257 dev tasks carry ids running past 700, so nothing
may index them by position or assume `id == line number`; `by_id` is the only
supported lookup.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

#: Repo-relative home of the downloaded official artifacts. Under `notes/`,
#: which is gitignored: this is third-party data, not ours to redistribute.
BENCHMARK_DIR = Path("notes/paper/benchmarks/infiagent_dabench")

#: The questions/labels files were downloaded to the benchmark root, the tables
#: to `source/`. Both are searched rather than one being moved, because moving a
#: file whose hash is about to be recorded as immutable is exactly the wrong
#: habit to build.
_SEARCH_DIRS = (BENCHMARK_DIR, BENCHMARK_DIR / "source")

QUESTIONS_NAME = "da-dev-questions.jsonl"
LABELS_NAME = "da-dev-labels.jsonl"
TABLES_DIRNAME = "da-dev-tables"


@dataclass(frozen=True)
class Task:
    """One benchmark question, exactly as published."""

    id: int
    question: str
    constraints: str
    answer_format: str
    file_name: str
    level: str
    concepts: tuple[str, ...]
    #: `[(field_name, official_value_as_string), ...]`, order as published.
    #: Values stay strings: "34.65" and "Switzerland" arrive through the same
    #: channel, and deciding which is numeric is the grader's job, not the
    #: loader's.
    answers: tuple[tuple[str, str], ...]

    @property
    def answer_fields(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.answers)


def _find(name: str) -> Path:
    for directory in _SEARCH_DIRS:
        candidate = directory / name
        if candidate.exists():
            return candidate
    searched = ", ".join(str(d / name) for d in _SEARCH_DIRS)
    raise FileNotFoundError(f"benchmark file {name!r} not found; looked in {searched}")


def tables_dir() -> Path:
    return _find(TABLES_DIRNAME)


def load_tasks() -> list[Task]:
    """Load and join the official questions and labels.

    A question with no label, or a label with no question, is a hard error
    rather than a skipped row. The full 257-task denominator is the headline of
    this evaluation; a loader that silently dropped a malformed record would
    shrink that denominator invisibly and flatter every rate computed from it.
    """
    questions = _read_jsonl(_find(QUESTIONS_NAME))
    labels = {rec["id"]: rec["common_answers"] for rec in _read_jsonl(_find(LABELS_NAME))}

    question_ids = {rec["id"] for rec in questions}
    if missing := question_ids - set(labels):
        raise ValueError(f"questions with no label: {sorted(missing)}")
    if orphaned := set(labels) - question_ids:
        raise ValueError(f"labels with no question: {sorted(orphaned)}")

    tasks = [
        Task(
            id=rec["id"],
            question=rec["question"],
            constraints=rec.get("constraints", ""),
            answer_format=rec.get("format", ""),
            file_name=rec["file_name"],
            level=rec["level"],
            concepts=tuple(rec.get("concepts", ())),
            answers=tuple((name, value) for name, value in labels[rec["id"]]),
        )
        for rec in questions
    ]
    return sorted(tasks, key=lambda t: t.id)


def by_id(tasks: list[Task]) -> dict[int, Task]:
    return {task.id: task for task in tasks}


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(tasks: list[Task]) -> dict:
    """Byte hashes of every official file this evaluation consumed.

    Only the tables actually referenced by a task are hashed. The downloaded
    directory is a superset (68 files for 52 referenced), and hashing the extras
    would record provenance for data no result depends on.
    """
    directory = tables_dir()
    referenced = sorted({task.file_name for task in tasks})

    tables: dict[str, dict] = {}
    missing: list[str] = []
    for name in referenced:
        path = directory / name
        if not path.exists():
            missing.append(name)
            continue
        tables[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}

    return {
        "questions": {
            "path": str(_find(QUESTIONS_NAME)),
            "sha256": sha256(_find(QUESTIONS_NAME)),
        },
        "labels": {
            "path": str(_find(LABELS_NAME)),
            "sha256": sha256(_find(LABELS_NAME)),
        },
        "tables_dir": str(directory),
        "tables_referenced": len(referenced),
        "tables": tables,
        "tables_missing": missing,
        "task_count": len(tasks),
        "answer_field_count": sum(len(task.answers) for task in tasks),
    }
