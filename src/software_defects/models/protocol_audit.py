"""Audit of the tuning protocol: hyperparameters are frozen before the final results exist (P4.6).

The audit reads only tracked files (frozen configurations, the training registry, the tuning-trial registries and the
evaluation registry), so it can be run at any time and its report is committed next to them. Per (model, scenario):

* R1   result runs without a frozen configuration are pre-tuning runs: a warning, they do not count yet;
* R2   the frozen file is intact (hash matches its settings, selection metric is validation PR-AUC, no test data used,
       git commit recorded);
* R3a  runs trained before the freeze with exactly the frozen configuration are *adopted* (the default configuration
       won): acceptable, because the tuning never read the test split;
* R4   a run trained after the freeze with another configuration is a violation; a run trained before it with another
       configuration is a pre-freeze (default) run that is superseded, a warning until it is retrained;
* R5   the frozen winner can be re-derived from the trial registries (nothing was edited by hand);
* R6   all tuning trials of a scenario share one seed, one subsample budget and one patience (fair comparison);
* R7   every tuning trial finished before the freeze;
* R8   no training or trial registry entry carries a test metric;
* R9   the runs of the pair are complete (3 seeds, or 5 folds x 2 seeds), a warning while runs are missing;
* R10  test evaluations that predate the freeze are disclosed as a warning: the selection never used them, but the
       strict order "freeze, then touch test" does not hold for them and the thesis must say so.
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from software_defects.data.defectors.split_generator import GROUP_KFOLD_N_FOLDS, GROUP_KFOLD_SCENARIOS, SplitScenario
from software_defects.models.evaluation.run_registry import is_smoke_entry, latest_by_run, read_registry
from software_defects.models.frozen_config import SELECTION_METRIC, FrozenConfig
from software_defects.models.hyperparameter_space import (
    DEFAULT_SEEDS_PER_FOLD,
    DEFAULT_SEEDS_PER_RUN,
    load_trial_entries,
    registry_entry_hash,
)

if TYPE_CHECKING:
    from software_defects.config import DatasetConfig

OK, WARNING, VIOLATION = "ok", "warning", "violation"


@dataclass
class Finding:
    """Outcome of one rule for one (model, scenario)."""

    rule: str
    subject: str
    severity: str
    message: str


class ProtocolAudit:
    """Check the frozen configurations and the registries against the protocol."""

    def __init__(self, config: DatasetConfig) -> None:
        """Initialize the audit.

        Args:
            config: Dataset configuration (decides where the registries and frozen files live).
        """
        self._config = config

    def run(self) -> list[Finding]:
        """Evaluate every rule for every (model, scenario) that has a frozen file or a result run."""
        registry = read_registry(self._config.run_registry_path)
        results = latest_by_run([e for e in registry if not is_smoke_entry(e)])
        evaluations = [e for e in read_registry(self._config.evaluation_registry_path) if not e.get("smoke")]
        frozen = self._load_frozen()

        pairs = sorted({(e["model"], e["scenario"]) for e in results.values()} | set(frozen))
        all_trials = {pair: load_trial_entries(self._config, *pair) for pair in pairs}
        findings = [self._check_no_test_metrics(registry + [e for t in all_trials.values() for e in t])]
        if not pairs:
            findings.append(Finding("R0", "all", WARNING, "Nothing to audit yet: no frozen configuration, no run"))
        for model, scenario in pairs:
            subject = f"{model} {scenario}"
            runs = [e for e in results.values() if (e["model"], e["scenario"]) == (model, scenario)]
            config = frozen.get((model, scenario))
            if isinstance(config, str):  # unreadable file: the string is the reason
                findings.append(Finding("R2", subject, VIOLATION, f"Frozen file is unreadable: {config}"))
                continue
            if config is None:
                findings.append(
                    Finding("R1", subject, WARNING, f"{len(runs)} pre-tuning runs, no frozen configuration yet")
                )
                continue
            trials = all_trials[(model, scenario)]
            evals = [e for e in evaluations if (e["model"], e["scenario"]) == (model, scenario)]
            findings.extend(
                [
                    self._check_integrity(subject, config),
                    self._check_runs(subject, runs, config),
                    self._check_selection(subject, trials, config),
                    self._check_uniform_budget(subject, trials, config),
                    self._check_tuning_before_freeze(subject, trials, config),
                    self._check_complete(subject, runs, config, scenario),
                    self._check_pre_freeze_evaluations(subject, evals, runs, config),
                ]
            )
        return findings

    def save(self, findings: list[Finding]) -> dict:
        """Write the report (tracked in git) and return it."""
        violations = [f for f in findings if f.severity == VIOLATION]
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "git_commit": self._git_commit(),
            "dataset": self._config.dataset_name,
            "n_violations": len(violations),
            "n_warnings": sum(f.severity == WARNING for f in findings),
            "passed": not violations,
            "findings": [asdict(f) for f in findings],
        }
        path = self._config.protocol_audit_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    # ---- rules -----------------------------------------------------------------------------------------------

    @staticmethod
    def _check_no_test_metrics(entries: list[dict]) -> Finding:
        bad = sorted({key for entry in entries for key in entry if key.lower().startswith("test")})
        if bad:
            return Finding("R8", "all", VIOLATION, f"Training or trial registry entries carry test fields: {bad}")
        return Finding("R8", "all", OK, f"No test metric in {len(entries)} training and trial entries")

    @staticmethod
    def _check_integrity(subject: str, config: FrozenConfig) -> Finding:
        problems = []
        if config.recomputed_hash() != config.config_hash:
            problems.append("config_hash does not match the stored settings (edited by hand?)")
        if config.selection.get("metric") != SELECTION_METRIC:
            problems.append(f"selection metric is {config.selection.get('metric')!r}, not {SELECTION_METRIC!r}")
        if config.test_data_touched:
            problems.append("file says test data was touched during tuning")
        if problems:
            return Finding("R2", subject, VIOLATION, "; ".join(problems))
        if not config.git_commit:
            return Finding("R2", subject, WARNING, "Frozen file is intact but records no git commit")
        return Finding("R2", subject, OK, "Frozen file is intact")

    @staticmethod
    def _check_runs(subject: str, runs: list[dict], config: FrozenConfig) -> Finding:
        frozen_at = datetime.fromisoformat(config.frozen_at)
        after_other, before_other, adopted, after_same = [], [], [], []
        for run in runs:
            same = registry_entry_hash(run) == config.config_hash
            late = datetime.fromisoformat(run["timestamp"]) >= frozen_at
            key = (run["fold"], run["seed"])
            if same:
                (after_same if late else adopted).append(key)
            else:
                (after_other if late else before_other).append(key)
        if after_other:
            return Finding(
                "R4",
                subject,
                VIOLATION,
                f"Runs (fold, seed) {sorted(after_other)} were trained after the freeze with another configuration",
            )
        parts = [f"{len(after_same)} runs trained after the freeze with the frozen configuration"]
        if adopted:
            parts.append(f"{len(adopted)} older runs adopted (same configuration, trained before the freeze; R3a)")
        if before_other:
            return Finding(
                "R4",
                subject,
                WARNING,
                f"{len(before_other)} pre-freeze runs use another configuration and are superseded; retrain them "
                f"with finetune-all. {'; '.join(parts)}",
            )
        return Finding("R4", subject, OK, "; ".join(parts))

    @staticmethod
    def _check_selection(subject: str, trials: list[dict], config: FrozenConfig) -> Finding:
        by_trial = {}
        for entry in trials:  # the registries are append-only: the latest entry of a trial counts
            by_trial[entry["trial_id"]] = entry
        problems = []
        scores = {}
        for recorded in config.trials:
            entry = by_trial.get(recorded["trial_id"])
            if entry is None or registry_entry_hash(entry) != recorded["config_hash"]:
                problems.append(f"trial {recorded['trial_id']} is not in the trial registries")
                continue
            if entry["best_val_pr_auc"] != recorded["best_val_pr_auc"] and not _both_nan(
                entry["best_val_pr_auc"], recorded["best_val_pr_auc"]
            ):
                problems.append(f"trial {recorded['trial_id']} score differs from the trial registry")
            value = entry["best_val_pr_auc"]
            scores[recorded["trial_id"]] = float("-inf") if value is None or math.isnan(value) else value
        if scores:
            winner = max(scores, key=scores.get)
            if winner != config.selection.get("best_trial"):
                problems.append(f"registry winner is {winner}, frozen file says {config.selection.get('best_trial')}")
            winning = by_trial.get(config.selection.get("best_trial"))
            if winning is not None and registry_entry_hash(winning) != config.config_hash:
                problems.append("frozen settings are not those of the winning trial")
        if problems:
            return Finding("R5", subject, VIOLATION, "; ".join(problems))
        return Finding("R5", subject, OK, f"Winner {config.selection.get('best_trial')} re-derived from the registries")

    @staticmethod
    def _check_uniform_budget(subject: str, trials: list[dict], config: FrozenConfig) -> Finding:
        ids = {t["trial_id"] for t in config.trials}
        used = {e["trial_id"]: e for e in trials if e["trial_id"] in ids}
        keys = ("seed", "max_train_samples", "max_val_samples", "early_stopping_patience")
        budgets = {tuple(e["training_config"].get(k) for k in keys) for e in used.values()}
        if len(budgets) > 1:
            return Finding("R6", subject, VIOLATION, f"Trials differ in {keys}: {sorted(budgets, key=str)}")
        return Finding("R6", subject, OK, f"{len(used)} trials share one budget")

    @staticmethod
    def _check_tuning_before_freeze(subject: str, trials: list[dict], config: FrozenConfig) -> Finding:
        frozen_at = datetime.fromisoformat(config.frozen_at)
        ids = {t["trial_id"] for t in config.trials}
        late = sorted(
            e["trial_id"] for e in trials if e["trial_id"] in ids and datetime.fromisoformat(e["timestamp"]) > frozen_at
        )
        # A trial re-run after the freeze would be a second, unfrozen look at the data
        if late:
            return Finding("R7", subject, VIOLATION, f"Trials {late} finished after the freeze")
        return Finding("R7", subject, OK, "All trials finished before the freeze")

    @staticmethod
    def _check_complete(subject: str, runs: list[dict], config: FrozenConfig, scenario: str) -> Finding:
        kfold = SplitScenario(scenario) in GROUP_KFOLD_SCENARIOS
        expected = GROUP_KFOLD_N_FOLDS * DEFAULT_SEEDS_PER_FOLD if kfold else DEFAULT_SEEDS_PER_RUN
        got = len({(r["fold"], r["seed"]) for r in runs if registry_entry_hash(r) == config.config_hash})
        if got >= expected:
            return Finding("R9", subject, OK, f"{got}/{expected} runs with the frozen configuration")
        return Finding(
            "R9", subject, WARNING, f"{got}/{expected} runs with the frozen configuration (campaign not finished)"
        )

    @staticmethod
    def _check_pre_freeze_evaluations(
        subject: str, evals: list[dict], runs: list[dict], config: FrozenConfig
    ) -> Finding:
        frozen_at = datetime.fromisoformat(config.frozen_at)
        early = [e for e in evals if datetime.fromisoformat(e["timestamp"]) < frozen_at]
        if not early:
            return Finding("R10", subject, OK, "No test evaluation predates the freeze")
        same = {
            (r["fold"], r["seed"])
            for r in runs
            if registry_entry_hash(r) == config.config_hash and datetime.fromisoformat(r["timestamp"]) < frozen_at
        }
        return Finding(
            "R10",
            subject,
            WARNING,
            f"{len(early)} test evaluations predate the freeze ({len(same)} runs of them are adopted with the frozen "
            "configuration). The selection used validation data only; disclose that the default configuration was "
            "evaluated on test before the tuning, and never report an evaluation of a superseded configuration",
        )

    # ---- inputs ----------------------------------------------------------------------------------------------

    def _load_frozen(self) -> dict[tuple[str, str], FrozenConfig | str]:
        """Frozen files by (model, scenario); an unreadable file maps to the reason."""
        directory = self._config.tuning_dir / "frozen"
        loaded: dict[tuple[str, str], FrozenConfig | str] = {}
        for path in sorted(directory.glob("*.json")) if directory.exists() else []:
            try:
                config = FrozenConfig.load(path)
            except (ValueError, TypeError, KeyError) as error:
                model, _, scenario = path.stem.partition("_")
                loaded[(model, scenario)] = f"{path.name}: {error}"
                continue
            loaded[(config.model, config.scenario)] = config
        return loaded

    def _git_commit(self) -> str | None:
        try:
            output = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=self._config.project_root, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return output.stdout.strip() or None


def _both_nan(first: float | None, second: float | None) -> bool:
    return all(v is None or (isinstance(v, float) and math.isnan(v)) for v in (first, second))
