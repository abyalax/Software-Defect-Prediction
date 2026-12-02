"""Train/validation learning curves and an overfit check, read from the run registries (P4.4)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pandas as pd

from software_defects.data.defectors.split_generator import SplitScenario
from software_defects.models.evaluation.run_registry import is_smoke_entry, latest_by_run, read_registry
from software_defects.models.hyperparameter_space import load_trial_entries

if TYPE_CHECKING:
    from pathlib import Path

    from software_defects.config import DatasetConfig

# Validation loss this far above its minimum, while the training loss kept falling, counts as overfitting
MODEL_KEYS = ("codebert", "codet5")
SCENARIO_NAMES = tuple(scenario.value for scenario in SplitScenario)
OVERFIT_TOLERANCE = 0.02
MIN_EPOCHS_TO_JUDGE = 3


def overfit_summary(history: list[dict]) -> dict:
    """Judge one run from its epoch history.

    Args:
        history: One dict per epoch with ``train_loss``, ``val_loss`` and ``val_pr_auc`` (as in the registry).

    Returns:
        ``status`` (``overfit``, ``ok`` or ``short`` when fewer than 3 epochs exist), the epoch of lowest validation
        loss, how far the last validation loss sits above that minimum, and the train/validation loss gap at the
        best-PR-AUC epoch.
    """
    if not history:
        return {"status": "short", "epochs": 0}
    val_losses = [record["val_loss"] for record in history]
    min_index = min(range(len(history)), key=lambda i: val_losses[i])
    best_index = max(range(len(history)), key=lambda i: _finite(history[i]["val_pr_auc"]))
    last = history[-1]
    rise = last["val_loss"] - val_losses[min_index]
    train_still_falling = history[min_index]["train_loss"] - last["train_loss"] > 0
    if len(history) < MIN_EPOCHS_TO_JUDGE:
        status = "short"
    elif rise > OVERFIT_TOLERANCE and train_still_falling:
        status = "overfit"
    else:
        status = "ok"
    return {
        "status": status,
        "epochs": len(history),
        "best_epoch": history[best_index]["epoch"],
        "min_val_loss_epoch": history[min_index]["epoch"],
        "val_loss_rise": rise,
        "final_train_loss": last["train_loss"],
        "final_val_loss": last["val_loss"],
        "gap_at_best_epoch": history[best_index]["val_loss"] - history[best_index]["train_loss"],
    }


def _finite(value: float) -> float:
    """Treat NaN PR-AUC as the worst value when picking a best epoch."""
    return float("-inf") if value is None or math.isnan(value) else value


def run_label(entry: dict) -> str:
    """Short label of a run: trial id, fold and seed."""
    parts = [entry["trial_id"]] if entry.get("trial_id") else []
    if entry["scenario"].startswith("Group_KFold"):
        parts.append(f"fold{entry['fold']}")
    parts.append(f"seed{entry['seed']}")
    return "_".join(parts)


def plot_learning_curves(entries: list[dict], path: Path, title: str) -> None:
    """Draw train (solid) and validation (dashed) loss plus validation PR-AUC of several runs into one figure."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    figure, (loss_axis, pr_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.get_cmap("tab20")
    for index, entry in enumerate(entries):
        history = entry["history"]
        epochs = [record["epoch"] for record in history]
        color = colors(index % 20)
        label = run_label(entry)
        loss_axis.plot(epochs, [r["train_loss"] for r in history], color=color, label=label)
        loss_axis.plot(epochs, [r["val_loss"] for r in history], color=color, linestyle="--")
        pr_axis.plot(epochs, [r["val_pr_auc"] for r in history], color=color, marker="o", label=label)
        best = entry.get("best_epoch")
        if best:
            pr_axis.scatter([best], [history[best - 1]["val_pr_auc"]], color=color, s=120, facecolors="none")
    loss_axis.set(title="Loss (solid = train, dashed = val)", xlabel="epoch", ylabel="loss")
    pr_axis.set(title="Validation PR-AUC (circle = best epoch)", xlabel="epoch", ylabel="PR-AUC")
    pr_axis.legend(fontsize=7, ncol=2)
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def write_learning_curves(
    config: DatasetConfig, stage: str, models: list[str] | None = None, scenarios: list[str] | None = None
) -> pd.DataFrame:
    """Plot every (model, scenario) of one stage and write the overfit summary CSV.

    Args:
        config: Dataset configuration (decides the registry and the output folder).
        stage: ``final`` (study runs) or ``tuning`` (search trials).
        models: Only these models (default: all in the registry).
        scenarios: Only these scenarios (default: all in the registry).

    Returns:
        One row per run with the overfit summary (empty when the registry has no matching run).
    """
    if stage == "final":
        # Result runs of the registry: the latest entry per run, smoke tests left out
        candidates = list(
            latest_by_run([e for e in read_registry(config.run_registry_path) if not is_smoke_entry(e)]).values()
        )
    else:
        candidates = [
            entry
            for model in MODEL_KEYS
            for scenario in SCENARIO_NAMES
            for entry in load_trial_entries(config, model, scenario)
        ]
    entries = [
        entry
        for entry in candidates
        if (models is None or entry["model"] in models)
        and (scenarios is None or entry["scenario"] in scenarios)
        and entry.get("history")
    ]
    rows: list[dict] = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for entry in entries:
        groups.setdefault((entry["model"], entry["scenario"]), []).append(entry)
    for (model, scenario), group in sorted(groups.items()):
        out = config.curves_dir / stage / f"{model}_{scenario}.png"
        plot_learning_curves(group, out, f"{model} | {scenario} | {stage}")
        for entry in group:
            rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "run": run_label(entry),
                    "stage": stage,
                    "stopped_early": entry.get("stopped_early"),
                    **overfit_summary(entry["history"]),
                }
            )
    summary = pd.DataFrame(rows)
    if len(summary):
        config.curves_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(config.curves_dir / f"learning_curve_summary_{stage}.csv", index=False)
    return summary
