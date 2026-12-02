"""Hyperparameter tuning of a Transformer classifier, separately per scenario (P4.2 to P4.5).

Protocol:

* Candidates: the default configuration (``t00``) plus a seeded random subset of the grid in
  ``hyperparameter_space``; the same candidates for every scenario of a model.
* Each trial trains on (a stratified subsample of) the train split and is scored on (a subsample of) the validation
  split only. Trials run with ``evaluate=False``, so the test split is never loaded. Early stopping on validation
  PR-AUC ends a trial early.
* The winner is the trial with the highest best-epoch validation PR-AUC. It is written to a frozen configuration file
  before any final run starts (``FrozenConfig``). The decision threshold of the final runs is chosen on validation
  scores by ``ModelEvaluator``, with the same F1 search as the baselines.
* Group K-Fold scenarios are tuned on fold 0 only and the result is frozen for all five folds.
* Every trial has its own registry file and checkpoint folder, so trials never see each other's runs or checkpoints.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from software_defects.data.defectors.split_generator import GROUP_KFOLD_SCENARIOS, SplitScenario
from software_defects.models.evaluation.run_registry import is_smoke_entry, read_registry
from software_defects.models.experiments.training_experiment import (
    REPORT_CLASS_NAMES,
    TRAINABLE_MODELS,
    ModelFactory,
    TrainingExperiment,
)
from software_defects.models.frozen_config import SELECTION_METRIC, FrozenConfig
from software_defects.models.hyperparameter_space import (
    DEFAULT_SEARCH_SEED,
    Hyperparameters,
    HyperparameterSpace,
    Trial,
    benchmark_rates,
    estimate_hours,
    load_trial_entries,
    manifest_split_sizes,
    registry_entry_hash,
    training_config_hash,
)
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig
from software_defects.reporting.learning_curves import overfit_summary

if TYPE_CHECKING:
    from collections.abc import Callable

    from software_defects.config import DatasetConfig
    from software_defects.data.defectors.tokenizer import DefectorsTokenizer

TUNE_FOLD = 0
__all__ = ["HyperparameterTuner", "TUNE_FOLD", "load_trial_entries"]


class HyperparameterTuner:
    """Search, select and freeze the hyperparameters of one model, one scenario at a time."""

    def __init__(
        self,
        config: DatasetConfig,
        model_key: str,
        input_dir: Path,
        base_training: TrainingConfig,
        classifier_config: ClassifierConfig | None = None,
        space: HyperparameterSpace | None = None,
        n_trials: int = 5,
        search_seed: int = DEFAULT_SEARCH_SEED,
        tune_seed: int = 42,
        tune_train_samples: int | None = 15_000,
        tune_val_samples: int | None = 8_000,
        model_factory: ModelFactory | None = None,
        tokenizer: DefectorsTokenizer | None = None,
        keep_trial_checkpoints: bool = False,
        log: Callable[[str], None] = print,
    ) -> None:
        """Initialize the tuner.

        Args:
            config: Dataset configuration.
            model_key: ``codebert`` or ``codet5``.
            input_dir: Directory with the pipeline output (tokenized parquet files).
            base_training: Fixed settings (micro-batch size, precision, class weight, patience, ...). Its own tuned
                values (learning rate, epochs, ...) are the default configuration, trial ``t00``.
            classifier_config: Classifier settings; defaults to the pre-trained backbone of ``model_key``.
            space: Search space; defaults to ``HyperparameterSpace.for_model``.
            n_trials: Number of trials per scenario, default configuration included.
            search_seed: Seed of the random draw of the candidates.
            tune_seed: Training seed of every trial (one seed per trial keeps the budget small).
            tune_train_samples: Stratified train subsample per trial (None = the full train split).
            tune_val_samples: Stratified validation subsample per trial (None = the full validation split).
            model_factory: Builds the classifier (tests inject a tiny random model).
            tokenizer: Tokenizer wrapper (tests inject an offline one).
            keep_trial_checkpoints: Keep the checkpoints of finished trials (they are not needed again).
            log: Receives progress lines.

        Raises:
            ValueError: If ``model_key`` is not trainable or early stopping is off.
        """
        if model_key not in TRAINABLE_MODELS:
            raise ValueError(f"Unknown model '{model_key}'; expected one of {sorted(TRAINABLE_MODELS)}")
        if base_training.early_stopping_patience is None:
            raise ValueError("Tuning needs early stopping: set early_stopping_patience (P4.4)")
        self._config = config
        self._model_key = model_key
        self._input_dir = Path(input_dir)
        self._base = base_training
        self._classifier = classifier_config or ClassifierConfig(
            pretrained_name=TRAINABLE_MODELS[model_key][1], cache_dir=str(config.model_cache_dir)
        )
        self._space = space or HyperparameterSpace.for_model(model_key)
        self._n_trials = n_trials
        self._search_seed = search_seed
        self._tune_seed = tune_seed
        self._train_limit = tune_train_samples
        self._val_limit = tune_val_samples
        self._model_factory = model_factory
        self._tokenizer = tokenizer
        self._keep_checkpoints = keep_trial_checkpoints
        self._log = log

    def trials(self) -> list[Trial]:
        """Candidates of this model (identical for every scenario)."""
        anchor = Hyperparameters.from_training_config(self._base)
        return self._space.trials(anchor, self._n_trials, self._model_key, self._search_seed)

    def trial_config(self, trial: Trial) -> TrainingConfig:
        """Training configuration of a trial: tuned values, shared fixed settings, subsample limits, tune seed."""
        base = replace(
            self._base,
            seed=self._tune_seed,
            max_train_samples=self._train_limit,
            max_val_samples=self._val_limit,
        )
        return trial.hyperparameters.to_training_config(base)

    def plan(self, scenarios: list[SplitScenario]) -> pd.DataFrame:
        """Trials per scenario with an upper-bound hour estimate (from the newest ``benchmark-model`` run).

        Returns:
            One row per (scenario, trial); ``hours_max`` is None until ``benchmark-model`` has been run for the model.
        """
        sizes = manifest_split_sizes(self._config)
        rates = benchmark_rates(self._config, REPORT_CLASS_NAMES[self._model_key])
        rows = []
        for scenario in scenarios:
            n_train, n_val, _ = sizes.get(scenario.value, (0, 0, 0))
            n_train = min(n_train, self._train_limit) if self._train_limit and n_train else n_train
            n_val = min(n_val, self._val_limit) if self._val_limit and n_val else n_val
            for trial in self.trials():
                hp = trial.hyperparameters
                rows.append(
                    {
                        "model": self._model_key,
                        "scenario": scenario.value,
                        "trial": trial.trial_id,
                        "lr": hp.learning_rate,
                        "eff_batch": hp.effective_batch_size,
                        "epochs": hp.epochs,
                        "warmup": hp.warmup_ratio,
                        "wd": hp.weight_decay,
                        "hours_max": estimate_hours(hp.epochs, n_train, n_val, rates),
                    }
                )
        return pd.DataFrame(rows)

    def run(self, scenario: SplitScenario, force: bool = False) -> FrozenConfig:
        """Run (or resume) the trials of one scenario, then freeze the winner.

        Finished trials are skipped, so an interrupted tuning continues where it stopped.

        Args:
            scenario: Scenario to tune (Group K-Fold: fold 0).
            force: Tune again although a frozen configuration exists. Refused once runs trained after the freeze
                exist for it.

        Returns:
            The frozen configuration (the existing one when it was already frozen and ``force`` is off).

        Raises:
            ValueError: If ``force`` would invalidate runs that already used the frozen configuration.
        """
        path = self._config.frozen_config_path(self._model_key, scenario.value)
        if path.exists() and not force:
            self._log(f"[{self._model_key} {scenario.value}] already frozen: {path}")
            return FrozenConfig.load(path)
        if path.exists() and self._runs_after_freeze(scenario, FrozenConfig.load(path)):
            raise ValueError(
                f"Refusing to re-tune {self._model_key} {scenario.value}: runs were trained after the freeze with "
                "the frozen configuration (changing it afterwards breaks the protocol of P4.6)."
            )

        fold = TUNE_FOLD if scenario in GROUP_KFOLD_SCENARIOS else None
        for trial in self.trials():
            config = self.trial_config(trial)
            if not force and self._finished_entry(scenario, trial, config) is not None:
                self._log(f"[{self._model_key} {scenario.value}] {trial.trial_id} already done")
                continue
            self._log(f"[{self._model_key} {scenario.value}] {trial.trial_id}: {trial.hyperparameters}")
            checkpoint_dir = self._config.tuning_checkpoint_dir / f"{self._model_key}_{scenario.value}_{trial.trial_id}"
            experiment = TrainingExperiment(
                self._config,
                self._model_key,
                self._input_dir,
                training_config=config,
                classifier_config=self._classifier,
                model_factory=self._model_factory,
                tokenizer=self._tokenizer,
                checkpoint_dir=checkpoint_dir,
                registry_path=self._config.trial_registry_path(self._model_key, scenario.value, trial.trial_id),
                evaluate=False,  # tuning never reads the test split
                rerun=True,
                report_pipeline="hyperparameter_tuning",
            )
            experiment.run(scenario, seeds=[self._tune_seed], fold=fold, resume=not force)
            if not self._keep_checkpoints:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)

        return self._freeze(scenario, path)

    def _freeze(self, scenario: SplitScenario, path: Path) -> FrozenConfig:
        """Pick the winner from the trial registries and write the frozen configuration."""
        finished = []
        for trial in self.trials():
            entry = self._finished_entry(scenario, trial, self.trial_config(trial))
            if entry is None:
                raise RuntimeError(f"Trial {trial.trial_id} has no finished entry in its registry")
            finished.append((trial, entry))

        def score(item: tuple[Trial, dict]) -> float:
            value = item[1]["best_val_pr_auc"]
            return float("-inf") if value is None or math.isnan(value) else value

        winner, entry = max(finished, key=score)  # max keeps the first of equal scores, i.e. the earlier trial
        selection = {
            "best_trial": winner.trial_id,
            "best_val_pr_auc": entry["best_val_pr_auc"],
            "default_val_pr_auc": finished[0][1]["best_val_pr_auc"],
            "gain_over_default": score((winner, entry)) - score(finished[0]),
            "n_trials": len(finished),
            "search_seed": self._search_seed,
            "tune_seed": self._tune_seed,
            "tune_fold": TUNE_FOLD if scenario in GROUP_KFOLD_SCENARIOS else None,
            "tune_train_samples": self._train_limit,
            "tune_val_samples": self._val_limit,
            "best_trial_overfit": overfit_summary(entry["history"]),
        }
        trials = [
            {
                "trial_id": trial.trial_id,
                "hyperparameters": asdict(trial.hyperparameters),
                "config_hash": registry_entry_hash(item),
                "best_val_pr_auc": item["best_val_pr_auc"],
                "best_epoch": item["best_epoch"],
                "epochs_run": item["epochs_run"],
                "stopped_early": item["epochs_run"] < item["training_config"]["epochs"],
                "train_seconds": item["train_seconds"],
                "timestamp": item["timestamp"],
            }
            for trial, item in finished
        ]
        # The frozen settings are those of the winning trial, minus the subsample limits of the search
        final_config = replace(self.trial_config(winner), max_train_samples=None, max_val_samples=None)
        frozen = FrozenConfig.build(
            self._model_key,
            scenario.value,
            final_config,
            self._classifier,
            selection,
            trials,
            self._git_commit(),
        )
        frozen.save(path)
        self._log(
            f"[{self._model_key} {scenario.value}] frozen {winner.trial_id} "
            f"({SELECTION_METRIC}={entry['best_val_pr_auc']:.4f}) -> {path}"
        )
        return frozen

    def _finished_entry(self, scenario: SplitScenario, trial: Trial, config: TrainingConfig) -> dict | None:
        """Latest entry of this exact trial (same configuration, seed and subsample budget), tagged ``trial_id``."""
        expected = training_config_hash(config, self._classifier)
        path = self._config.trial_registry_path(self._model_key, scenario.value, trial.trial_id)
        match = None
        for entry in read_registry(path):
            recorded = entry.get("training_config", {})
            if (
                entry.get("model") == self._model_key
                and entry.get("scenario") == scenario.value
                and registry_entry_hash(entry) == expected
                and recorded.get("seed") == config.seed
                and recorded.get("max_train_samples") == config.max_train_samples
                and recorded.get("max_val_samples") == config.max_val_samples
            ):
                match = {**entry, "trial_id": trial.trial_id}
        return match

    def _runs_after_freeze(self, scenario: SplitScenario, frozen: FrozenConfig) -> bool:
        """Whether a result run of this pair was trained after the freeze (it then used the frozen configuration)."""
        frozen_at = datetime.fromisoformat(frozen.frozen_at)
        return any(
            entry.get("model") == self._model_key
            and entry.get("scenario") == scenario.value
            and not is_smoke_entry(entry)
            and datetime.fromisoformat(entry["timestamp"]) >= frozen_at
            for entry in read_registry(self._config.run_registry_path)
        )

    def _git_commit(self) -> str | None:
        """Current commit hash of the project, or None outside a git checkout."""
        try:
            output = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self._config.project_root,
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return output.stdout.strip() or None
