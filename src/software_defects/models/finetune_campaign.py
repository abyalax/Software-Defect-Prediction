"""Fine-tune both Transformers on all 7 scenarios with the protocol seeds and record every run (P3.11).

The plan is 35 runs per model (3 seeds for each of the 5 non-fold scenarios, 2 seeds for each of the 5 folds of the 2
Group K-Fold scenarios), 70 runs in total. Each run goes through ``TrainingExperiment`` (train, evaluate on test
with the validation threshold, prune checkpoints) with the configuration frozen by ``tune`` for its model and
scenario, so the test split is read only after the hyperparameters are frozen.

The campaign is built to be interrupted: a run that is already evaluated with the frozen configuration is skipped, a run
that was cut off continues from its ``*_last.pt`` checkpoint, and ``max_hours`` stops cleanly between groups of runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from software_defects.data.defectors.split_generator import (
    GROUP_KFOLD_N_FOLDS,
    GROUP_KFOLD_SCENARIOS,
    SplitScenario,
)
from software_defects.models.evaluation.model_evaluator import ModelEvaluator
from software_defects.models.evaluation.run_registry import is_smoke_entry, latest_by_run, read_registry, run_name
from software_defects.models.experiments.training_experiment import (
    REPORT_CLASS_NAMES,
    TRAINABLE_MODELS,
    ModelFactory,
    TrainingExperiment,
)
from software_defects.models.frozen_config import FrozenConfig
from software_defects.models.hyperparameter_space import (
    benchmark_rates,
    estimate_hours,
    manifest_split_sizes,
    registry_entry_hash,
)
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from software_defects.config import DatasetConfig
    from software_defects.data.defectors.tokenizer import DefectorsTokenizer

MAIN_SCENARIOS = [scenario for scenario in SplitScenario if scenario != SplitScenario.CROSS_DOMAIN_DEFAULT]
MODEL_KEYS = list(TRAINABLE_MODELS)
DEFAULT_TRIAL = "t00"


@dataclass(frozen=True)
class PlannedRun:
    """One run of the plan."""

    model: str
    scenario: SplitScenario
    fold: int
    seed: int

    @property
    def name(self) -> str:
        """Run name used by the registries and the checkpoints."""
        return run_name(self.model, self.scenario.value, self.fold, self.seed)


class FineTuningCampaign:
    """Plan, resume and execute the final fine-tuning runs."""

    def __init__(
        self,
        config: DatasetConfig,
        input_dir: Path,
        models: list[str] | None = None,
        scenarios: list[SplitScenario] | None = None,
        fold: int | None = None,
        seeds: list[int] | None = None,
        checkpoint_dir: Path | None = None,
        keep_last: bool = False,
        model_factory: ModelFactory | None = None,
        tokenizer: DefectorsTokenizer | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        """Initialize the campaign.

        Args:
            config: Dataset configuration.
            input_dir: Directory with the pipeline output (tokenized parquet files).
            models: Models to train (default: both).
            scenarios: Scenarios to train on (default: all 7).
            fold: Only this fold of the Group K-Fold scenarios (default: all 5).
            seeds: Override the protocol seeds (default: 42,43,44 or 42,43 per fold).
            checkpoint_dir: Directory for checkpoints (default: ``artifacts/model/<dataset>``).
            keep_last: Keep ``*_last.pt`` of finished runs (they are only needed to resume).
            model_factory: Builds the classifier (tests inject a tiny random model).
            tokenizer: Tokenizer wrapper (tests inject an offline one).
            log: Receives progress lines.
        """
        self._config = config
        self._input_dir = Path(input_dir)
        self._models = models or MODEL_KEYS
        self._scenarios = scenarios or MAIN_SCENARIOS
        self._fold = fold
        self._seeds = seeds
        self._checkpoint_dir = checkpoint_dir
        self._keep_last = keep_last
        self._model_factory = model_factory
        self._tokenizer = tokenizer
        self._log = log
        for model in self._models:
            if model not in TRAINABLE_MODELS:
                raise ValueError(f"Unknown model '{model}'; expected one of {sorted(TRAINABLE_MODELS)}")
        if fold is not None and not any(scenario in GROUP_KFOLD_SCENARIOS for scenario in self._scenarios):
            raise ValueError("--fold is only valid for the Group_KFold scenarios")

    def planned_runs(self) -> list[PlannedRun]:
        """Every (model, scenario, fold, seed) of the plan, in execution order (scenario by scenario)."""
        plan = []
        for model in self._models:
            for scenario in self._scenarios:
                seeds = self._seeds or TrainingExperiment.default_seeds(scenario)
                if scenario in GROUP_KFOLD_SCENARIOS:
                    folds = [self._fold] if self._fold is not None else list(range(GROUP_KFOLD_N_FOLDS))
                else:
                    folds = [0]
                plan.extend(PlannedRun(model, scenario, fold, seed) for fold in folds for seed in seeds)
        return plan

    def frozen(self, model: str, scenario: SplitScenario) -> FrozenConfig | None:
        """Frozen configuration of a pair, None when it does not exist."""
        path = self._config.frozen_config_path(model, scenario.value)
        return FrozenConfig.load(path) if path.exists() else None

    def finished_runs(self) -> dict[str, str]:
        """Finished runs by run name, valued ``final`` or ``adopted``.

        A run is finished when its latest non-smoke training entry used exactly the frozen configuration (same hash)
        and it has been evaluated on test. ``final`` runs were trained after the freeze. ``adopted`` runs were trained
        earlier with the same configuration (the default configuration won the tuning): retraining them would only
        burn GPU hours, and the tuning never read their test results.
        """
        entries = latest_by_run([e for e in read_registry(self._config.run_registry_path) if not is_smoke_entry(e)])
        evaluated = ModelEvaluator(self._config).evaluated_runs()
        done: dict[str, str] = {}
        for name, entry in entries.items():
            frozen = self.frozen(entry["model"], SplitScenario(entry["scenario"]))
            if frozen is None or name not in evaluated or registry_entry_hash(entry) != frozen.config_hash:
                continue
            trained_after_freeze = datetime.fromisoformat(entry["timestamp"]) >= datetime.fromisoformat(
                frozen.frozen_at
            )
            done[name] = "final" if trained_after_freeze else "adopted"
        return done

    def status(self) -> pd.DataFrame:
        """Progress per (model, scenario): planned, done and pending runs, frozen or not, hours left (upper bound)."""
        done = self.finished_runs()
        plan = self.planned_runs()
        sizes = manifest_split_sizes(self._config)
        rows = []
        for model in self._models:
            rates = benchmark_rates(self._config, REPORT_CLASS_NAMES[model])
            for scenario in self._scenarios:
                runs = [run for run in plan if run.model == model and run.scenario == scenario]
                pending = [run for run in runs if run.name not in done]
                frozen = self.frozen(model, scenario)
                epochs = frozen.training_config["epochs"] if frozen else 0
                n_train, n_val, _ = sizes.get(scenario.value, (0, 0, 0))
                rows.append(
                    {
                        "model": model,
                        "scenario": scenario.value,
                        "planned": len(runs),
                        "done": len(runs) - len(pending),
                        "adopted": sum(done.get(run.name) == "adopted" for run in runs),
                        "pending": len(pending),
                        "frozen": frozen is not None,
                        "hours_left_max": (
                            estimate_hours(epochs, n_train, n_val, rates, runs=len(pending)) if epochs else None
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def run(self, max_hours: float | None = None) -> pd.DataFrame:
        """Run every pending run of the plan, one (model, scenario, fold) group at a time.

        Args:
            max_hours: Do not start a group that is expected to end after this many hours (the expectation is the
                duration per run of the previous group); the campaign can be started again to continue.

        Returns:
            One row per run handled in this call (empty when everything was already done).

        Raises:
            FileNotFoundError: Before any training, if a pending (model, scenario) has no frozen configuration.
        """
        done = self.finished_runs()
        pending = [run for run in self.planned_runs() if run.name not in done]
        self._log(f"{len(pending)} of {len(self.planned_runs())} runs pending")
        configs = {pair: self._configs_for(*pair) for pair in sorted({(r.model, r.scenario) for r in pending}, key=str)}

        start = time.monotonic()
        seconds_per_run = 0.0
        executed: list[pd.DataFrame] = []
        for (model, scenario, fold), seeds in self._groups(pending).items():
            elapsed = time.monotonic() - start
            if max_hours is not None and seconds_per_run and elapsed + seconds_per_run * len(seeds) > max_hours * 3600:
                self._log(f"Time budget of {max_hours} h reached after {elapsed / 3600:.2f} h; run again to continue")
                break
            training, classifier, legacy_ok = configs[(model, scenario)]
            experiment = TrainingExperiment(
                self._config,
                model,
                self._input_dir,
                training_config=training,
                classifier_config=classifier,
                model_factory=self._model_factory,
                tokenizer=self._tokenizer,
                checkpoint_dir=self._checkpoint_dir,
                evaluate=True,  # the test split is read here, after the freeze
                prune_last=not self._keep_last,
                accept_unsigned_resume=legacy_ok,
            )
            group_start = time.monotonic()
            rows = experiment.run(
                scenario, seeds=seeds, fold=fold if scenario in GROUP_KFOLD_SCENARIOS else None, resume=True
            )
            seconds_per_run = (time.monotonic() - group_start) / len(seeds)
            executed.append(rows)
        return pd.concat(executed, ignore_index=True) if executed else pd.DataFrame()

    def _configs_for(self, model: str, scenario: SplitScenario) -> tuple[TrainingConfig, ClassifierConfig, bool]:
        """Training and classifier configuration of a pair, and whether unsigned ``last.pt`` files may be resumed.

        Checkpoints written before runs carried a signature all come from the default configuration, so they may
        only be continued when the default configuration (trial ``t00``) is the frozen one.

        Raises:
            FileNotFoundError: If the pair was never frozen (the message names the command that creates the file).
        """
        frozen = FrozenConfig.load(self._config.frozen_config_path(model, scenario.value))
        legacy_ok = frozen.selection.get("best_trial") == DEFAULT_TRIAL
        return frozen.to_training_config(), frozen.to_classifier_config(str(self._config.model_cache_dir)), legacy_ok

    @staticmethod
    def _groups(pending: list[PlannedRun]) -> dict[tuple[str, SplitScenario, int], list[int]]:
        """Pending seeds per (model, scenario, fold), keeping the plan order."""
        groups: dict[tuple[str, SplitScenario, int], list[int]] = {}
        for run in pending:
            groups.setdefault((run.model, run.scenario, run.fold), []).append(run.seed)
        return groups
