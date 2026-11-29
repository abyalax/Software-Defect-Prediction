"""Helpers for the JSON-lines registries of training and evaluation runs."""

from __future__ import annotations

import json
from pathlib import Path

from software_defects.data.defectors.split_generator import GROUP_KFOLD_SCENARIOS, SplitScenario


def run_name(model: str, scenario: str, fold: int, seed: int) -> str:
    """Checkpoint stem ``[model]_[scenario][_fold<n>]_seed<s>`` (the same name the trainer uses)."""
    fold_part = f"_fold{fold}" if SplitScenario(scenario) in GROUP_KFOLD_SCENARIOS else ""
    return f"{model}_{scenario}{fold_part}_seed{seed}"


def entry_run_name(entry: dict) -> str:
    """Run name of a registry entry."""
    return run_name(entry["model"], entry["scenario"], int(entry["fold"]), int(entry["seed"]))


def read_registry(path: Path) -> list[dict]:
    """All entries of a registry file in write order (empty list when the file does not exist)."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_entry(path: Path, entry: dict) -> None:
    """Append one entry as a JSON line, creating the folder when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def latest_by_run(entries: list[dict]) -> dict[str, dict]:
    """Latest entry per run name (a run that was trained twice keeps its newest entry)."""
    latest: dict[str, dict] = {}
    for entry in entries:
        latest[entry_run_name(entry)] = entry
    return latest


def is_smoke_entry(entry: dict) -> bool:
    """True for runs trained or evaluated on a row-limited subset (smoke tests); they never count as results."""
    config = entry.get("training_config") or {}
    limits = ("max_train_samples", "max_val_samples", "max_test_samples")
    return bool(entry.get("smoke")) or any(config.get(key) is not None for key in limits)
