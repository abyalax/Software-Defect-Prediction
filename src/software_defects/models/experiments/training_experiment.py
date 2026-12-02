"""Fine-tune a Transformer classifier on one Defectors split scenario over several seeds."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import nn

from software_defects.data.defectors.split_generator import (
    GROUP_KFOLD_N_FOLDS,
    GROUP_KFOLD_SCENARIOS,
    DefectorsSplitGenerator,
    SplitScenario,
)
from software_defects.data.defectors.tokenizer import DefectorsTokenizer
from software_defects.models.evaluation.model_evaluator import EvalSplit, ModelEvaluator
from software_defects.models.evaluation.run_registry import (
    append_entry,
    is_smoke_entry,
    latest_by_run,
    read_registry,
    run_name,
)
from software_defects.models.hyperparameter_space import training_config_hash
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig
from software_defects.models.training.classifier_trainer import ClassifierTrainer
from software_defects.models.training.length_bucket_loader import LengthBucketLoader
from software_defects.models.transformers import CODEBERT_DEFAULT, CODET5_DEFAULT
from software_defects.models.transformers.codebert_classifier import CodeBertClassifier
from software_defects.models.transformers.codet5_small_classifier import CodeT5SmallClassifier
from software_defects.models.utils.checkpoint_pruner import checkpoint_files, directory_size, prune_files
from software_defects.reporting.reporter import ReportWritter

if TYPE_CHECKING:
    from software_defects.config import DatasetConfig

# model key -> (classifier class, default pretrained name); keys match the tokenized folders of the pipeline
TRAINABLE_MODELS: dict[str, tuple[type[nn.Module], str]] = {
    "codebert": (CodeBertClassifier, CODEBERT_DEFAULT),
    "codet5": (CodeT5SmallClassifier, CODET5_DEFAULT),
}
REPORT_CLASS_NAMES = {"codebert": "CodeBertClassifier", "codet5": "CodeT5SmallClassifier"}
DEFAULT_SEEDS_PER_RUN = 3
DEFAULT_SEEDS_PER_FOLD = 2
TOKENIZE_CHUNK = 2048
# A finished run is only reused when these settings equal the current ones (otherwise it is trained again)
SETUP_KEYS = (
    "learning_rate",
    "weight_decay",
    "epochs",
    "batch_size",
    "gradient_accumulation_steps",
    "warmup_ratio",
    "max_grad_norm",
    "max_length",
    "length_bucketing",
    "bucket_pool_factor",
    "class_weight",
)
TRAIN_ROW_KEYS = (
    "scenario",
    "model",
    "fold",
    "seed",
    "n_train",
    "n_val",
    "best_epoch",
    "epochs_run",
    "best_val_pr_auc",
    "train_seconds",
    "throughput_samples_per_second",
    "peak_vram_mib",
    "n_parameters",
    "precision",
    "effective_batch_size",
    "best_checkpoint",
)
TRAIN_ACTION, EVALUATE_ACTION, SKIP_ACTION = "train", "evaluate", "skip"

ModelFactory = Callable[[ClassifierConfig], nn.Module]


class TrainingExperiment:
    """Fine-tune one model per (fold, seed), evaluate it, and drop the checkpoints that are no longer needed.

    One run is a complete pipeline: train (model selected on validation PR-AUC) -> record the run -> delete
    ``last.pt`` -> evaluate on the test split (threshold chosen on validation only) -> save scores, metrics and the
    checkpoint hash -> delete ``best.pt``. The test split is therefore read only after the hyperparameters are
    frozen; use ``evaluate=False`` for tuning runs.

    Runs are resumable at every stage: a run that is already evaluated is skipped, a finished run whose
    ``best.pt`` is still on disk is only evaluated, and anything else is trained (continuing from ``last.pt``
    with ``resume=True``).
    """

    def __init__(
        self,
        config: DatasetConfig,
        model_key: str,
        input_dir: Path,
        training_config: TrainingConfig | None = None,
        classifier_config: ClassifierConfig | None = None,
        model_factory: ModelFactory | None = None,
        tokenizer: DefectorsTokenizer | None = None,
        checkpoint_dir: Path | None = None,
        registry_path: Path | None = None,
        evaluate: bool = True,
        prune_last: bool = True,
        prune_best: bool = True,
        rerun: bool = False,
        evaluation_registry_path: Path | None = None,
        prediction_dir: Path | None = None,
        accept_unsigned_resume: bool = False,
        report_pipeline: str = "model_training",
    ) -> None:
        """Initialize the experiment.

        Args:
            config: Dataset configuration.
            model_key: ``codebert`` or ``codet5``.
            input_dir: Directory with the pipeline output (the tokenized parquet files are read from it).
            training_config: Training loop settings.
            classifier_config: Classifier settings; defaults to the pre-trained backbone of ``model_key``.
            model_factory: Builds the classifier from its config (tests inject a tiny random model here).
            tokenizer: Tokenizer wrapper; defaults to the cached pre-trained tokenizer of ``model_key``.
            checkpoint_dir: Directory for checkpoints (default: ``artifacts/model/<dataset>``).
            registry_path: Run registry file (default: ``config.run_registry_path``).
            evaluate: Evaluate every run on the test split right after training (default). ``False`` trains only.
            prune_last: Delete ``last.pt`` (the resume state) as soon as the run is recorded.
            prune_best: Delete ``best.pt`` once the evaluation evidence is saved (needs ``evaluate``).
            rerun: Train runs again even when they are already finished.
            evaluation_registry_path: Evaluation registry file (default: ``config.evaluation_registry_path``).
            prediction_dir: Directory of the per-run score files (default: ``config.prediction_dir``).
            accept_unsigned_resume: Continue ``last.pt`` files written before checkpoints carried a run signature
                (safe only when those runs used this configuration, e.g. the default configuration won the tuning).
            report_pipeline: Report folder below ``artifacts/report/<dataset>`` (tuning trials use their own).

        Raises:
            ValueError: If ``model_key`` is not trainable.
        """
        if model_key not in TRAINABLE_MODELS:
            raise ValueError(f"Unknown model '{model_key}'; expected one of {sorted(TRAINABLE_MODELS)}")
        classifier_class, pretrained_name = TRAINABLE_MODELS[model_key]
        self._config = config
        self._model_key = model_key
        self._input_dir = Path(input_dir)
        self._training_config = training_config or TrainingConfig()
        self._classifier_config = classifier_config or ClassifierConfig(
            pretrained_name=pretrained_name, cache_dir=str(config.model_cache_dir)
        )
        self._model_factory: ModelFactory = model_factory or classifier_class
        self._tokenizer = tokenizer or DefectorsTokenizer(
            config, model_name=config.tokenizer_models[model_key], max_length=self._training_config.max_length
        )
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else config.model_dir
        self._registry_path = Path(registry_path) if registry_path else config.run_registry_path
        self._evaluate = evaluate
        self._prune_last = prune_last
        self._prune_best = prune_best and evaluate
        self._rerun = rerun
        self._accept_unsigned_resume = accept_unsigned_resume
        self._model_evaluator = ModelEvaluator(config, evaluation_registry_path, prediction_dir)
        self._reporter = ReportWritter(
            config=config,
            domain_data="defectors",
            pipeline=report_pipeline,
            class_name=REPORT_CLASS_NAMES[model_key],
        )

    @staticmethod
    def default_seeds(scenario: SplitScenario) -> list[int]:
        """Seeds of the protocol: 3 for the non-fold scenarios, 2 per fold for Group K-Fold."""
        count = DEFAULT_SEEDS_PER_FOLD if scenario in GROUP_KFOLD_SCENARIOS else DEFAULT_SEEDS_PER_RUN
        return [42 + offset for offset in range(count)]

    def run(
        self,
        scenario: SplitScenario,
        seeds: list[int] | None = None,
        fold: int | None = None,
        resume: bool = False,
    ) -> pd.DataFrame:
        """Train, evaluate and prune one model per (fold, seed).

        Args:
            scenario: Split scenario to train on.
            seeds: Random seeds; defaults to the protocol seeds of the scenario.
            fold: Specific fold (Group K-Fold only); all folds when None.
            resume: Continue unfinished runs from their last checkpoint.

        Returns:
            One row per (fold, seed) run handled by this call (training figures plus test metrics when evaluated).
            Runs that were already finished are skipped and not part of the frame.
        """
        return self._execute(scenario, seeds, fold, resume, train_missing=True)

    def evaluate_only(
        self, scenario: SplitScenario, seeds: list[int] | None = None, fold: int | None = None
    ) -> pd.DataFrame:
        """Evaluate finished runs whose ``best.pt`` is still on disk; never trains.

        Runs that are already evaluated are skipped. Runs without a checkpoint (or recorded with other settings)
        are reported and left alone.

        Raises:
            ValueError: If this experiment was created with ``evaluate=False``.
        """
        if not self._evaluate:
            raise ValueError("evaluate_only needs an experiment created with evaluate=True")
        return self._execute(scenario, seeds, fold, resume=False, train_missing=False)

    def _execute(
        self,
        scenario: SplitScenario,
        seeds: list[int] | None,
        fold: int | None,
        resume: bool,
        train_missing: bool,
    ) -> pd.DataFrame:
        """Shared loop of ``run`` and ``evaluate_only``."""
        seeds = seeds or self.default_seeds(scenario)
        if scenario in GROUP_KFOLD_SCENARIOS:
            folds = [fold] if fold is not None else list(range(GROUP_KFOLD_N_FOLDS))
        elif fold is not None:
            raise ValueError("--fold is only valid for the Group_KFold scenarios")
        else:
            folds = [0]

        stage = "training" if train_missing else "evaluation"
        title = f"{REPORT_CLASS_NAMES[self._model_key]} {stage} ({scenario.value})"
        self._reporter.display_section(title)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._reporter.display_text(f"Device: {device}")
        self._reporter.display_text(f"Training config: {asdict(self._training_config)}")
        self._reporter.display_text(
            f"Pipeline: {'train -> ' if train_missing else ''}{'evaluate on test -> ' if self._evaluate else ''}"
            f"prune last.pt: {self._prune_last}, prune best.pt: {self._prune_best}"
        )
        self._reporter.display_text()

        training_entries = latest_by_run([e for e in read_registry(self._registry_path) if not is_smoke_entry(e)])
        evaluated = self._model_evaluator.evaluated_runs()
        smoke = self._is_smoke()
        if smoke:
            self._reporter.display_text("Smoke run (row limits set): results are flagged and never reused or reported.")

        rows: list[dict] = []
        counts = {TRAIN_ACTION: 0, EVALUATE_ACTION: 0, SKIP_ACTION: 0}
        for fold_index in folds:
            plan = {seed: self._plan(scenario, fold_index, seed, training_entries, evaluated, smoke) for seed in seeds}
            if not train_missing:
                for seed, action in plan.items():
                    if action == TRAIN_ACTION:
                        self._reporter.display_warning(
                            f"{self._run_name(scenario, fold_index, seed)}: no best checkpoint to evaluate; left alone."
                        )
                        plan[seed] = SKIP_ACTION
            for seed, action in plan.items():
                counts[action] += 1
                if action == SKIP_ACTION:
                    self._reporter.display_text(f"Skip {self._run_name(scenario, fold_index, seed)}: nothing to do")
            if all(action == SKIP_ACTION for action in plan.values()):
                continue
            splits = self._load_splits(scenario, fold_index, self._needed_splits(plan))
            for seed in seeds:
                if plan[seed] == TRAIN_ACTION:
                    rows.append(self._run_once(splits, scenario, fold_index, seed, resume, smoke))
                elif plan[seed] == EVALUATE_ACTION:
                    rows.append(self._evaluate_finished(splits, scenario, fold_index, seed, training_entries, smoke))

        results = pd.DataFrame(rows)
        csv_name = "training_results.csv" if train_missing else "evaluation_runs.csv"
        results_path = self._reporter.save_csv(results, csv_name)
        self._reporter.update_summary(
            {
                "device": device,
                "scenario": scenario.value,
                "model": self._model_key,
                "seeds": seeds,
                "training_config": asdict(self._training_config),
                "classifier_config": asdict(self._classifier_config),
                "evaluate": self._evaluate,
                "prune_last": self._prune_last,
                "prune_best": self._prune_best,
                "n_runs": len(results),
                "n_trained": counts[TRAIN_ACTION],
                "n_evaluated_from_checkpoint": counts[EVALUATE_ACTION],
                "n_skipped": counts[SKIP_ACTION],
                "results_path": str(results_path),
            }
        )
        self._reporter.save_reports(
            text_filename=f"{stage}_{scenario.value}.txt",
            json_filename=f"{stage}_{scenario.value}.json",
        )
        return results

    def _is_smoke(self) -> bool:
        """True when any row limit is set (the run is a quick trial, not a result)."""
        config = self._training_config
        return any(
            limit is not None for limit in (config.max_train_samples, config.max_val_samples, config.max_test_samples)
        )

    def _plan(
        self,
        scenario: SplitScenario,
        fold: int,
        seed: int,
        training_entries: dict[str, dict],
        evaluated: set[str],
        smoke: bool,
    ) -> str:
        """Decide what a run still needs: ``skip``, ``evaluate`` (finished, checkpoint on disk) or ``train``."""
        if smoke or self._rerun:
            return TRAIN_ACTION
        name = self._run_name(scenario, fold, seed)
        entry = training_entries.get(name)
        if entry is None:
            return TRAIN_ACTION
        differing = [
            key
            for key in SETUP_KEYS
            if key in entry["training_config"] and entry["training_config"][key] != getattr(self._training_config, key)
        ]
        if differing:
            self._reporter.display_warning(
                f"{name}: the registry has a run with other settings ({', '.join(differing)}); training it again."
            )
            return TRAIN_ACTION
        best_exists = (self._checkpoint_dir / f"{name}_best.pt").is_file()
        if name in evaluated:
            return SKIP_ACTION
        if not self._evaluate:
            return SKIP_ACTION if best_exists else TRAIN_ACTION
        return EVALUATE_ACTION if best_exists else TRAIN_ACTION

    def _needed_splits(self, plan: dict[int, str]) -> tuple[str, ...]:
        """Splits to load for the runs of a fold: train/val for training, val/test for the evaluation."""
        actions = set(plan.values())
        needed: set[str] = set()
        if TRAIN_ACTION in actions:
            needed |= {"train", "val"}
        if self._evaluate and actions & {TRAIN_ACTION, EVALUATE_ACTION}:
            needed |= {"val", "test"}
        return tuple(name for name in ("train", "val", "test") if name in needed)

    def _run_once(
        self,
        splits: dict[str, EvalSplit],
        scenario: SplitScenario,
        fold: int,
        seed: int,
        resume: bool,
        smoke: bool,
    ) -> dict:
        """Train one (fold, seed) run, record it, prune ``last.pt``, then evaluate and prune ``best.pt``."""
        config = replace(self._training_config, seed=seed)
        train, val = splits["train"], splits["val"]

        pad_id = self._tokenizer.load_tokenizer().pad_token_id
        train_loader = LengthBucketLoader(
            train.ids,
            train.labels,
            config.batch_size,
            pad_id,
            shuffle=True,
            bucketing=config.length_bucketing,
            pool_factor=config.bucket_pool_factor,
            seed=seed,
        )
        val_loader = LengthBucketLoader(val.ids, val.labels, config.eval_batch_size, pad_id, False)

        name = self._run_name(scenario, fold, seed)
        best_path = self._checkpoint_dir / f"{name}_best.pt"
        torch.manual_seed(seed)
        model = self._model_factory(self._classifier_config)
        trainer = ClassifierTrainer(
            model,
            config,
            best_path=best_path,
            last_path=self._checkpoint_dir / f"{name}_last.pt",
            log=self._reporter.display_text,
            run_signature=f"{training_config_hash(config, self._classifier_config)}:{seed}",
            accept_unsigned=self._accept_unsigned_resume,
        )
        self._reporter.display_text(
            f"Run {name}: train={len(train.ids):,} val={len(val.ids):,} "
            f"effective batch={config.effective_batch_size} precision={trainer.precision}"
        )
        result = trainer.fit(train_loader, val_loader, train.labels, resume=resume)
        self._reporter.display_text(
            f"  best epoch {result.best_epoch}: val PR-AUC={result.best_val_pr_auc:.4f} | "
            f"{result.train_seconds:.1f}s, {result.throughput_samples_per_second:.1f} samples/s, "
            f"peak VRAM={'n/a' if result.peak_vram_mib is None else f'{result.peak_vram_mib:.0f} MiB'}"
        )

        row = {
            "scenario": scenario.value,
            "model": self._model_key,
            "fold": fold,
            "seed": seed,
            "n_train": len(train.ids),
            "n_val": len(val.ids),
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "best_val_pr_auc": result.best_val_pr_auc,
            "train_seconds": result.train_seconds,
            "throughput_samples_per_second": result.throughput_samples_per_second,
            "peak_vram_mib": result.peak_vram_mib,
            "n_parameters": result.n_parameters,
            "precision": result.precision,
            "effective_batch_size": config.effective_batch_size,
            "best_checkpoint": result.best_checkpoint,
        }
        self._append_registry(row, config, result.history)
        # The run is recorded: the resume state is useless from here on, so free its 1+ GB right away
        if self._prune_last:
            self._prune(name, ("last",))
        if self._evaluate:
            row.update(self._evaluate_and_prune(trainer, row, splits, config, best_path, "memory", smoke))
        self._reporter.display_text()
        return row

    def _evaluate_finished(
        self,
        splits: dict[str, EvalSplit],
        scenario: SplitScenario,
        fold: int,
        seed: int,
        training_entries: dict[str, dict],
        smoke: bool,
    ) -> dict:
        """Evaluate a run that was trained earlier: load its ``best.pt``, score, save evidence, prune."""
        name = self._run_name(scenario, fold, seed)
        entry = training_entries[name]
        config = replace(
            self._training_config, seed=seed, precision=entry.get("precision") or self._training_config.precision
        )
        best_path = self._checkpoint_dir / f"{name}_best.pt"
        trainer = ClassifierTrainer(
            self._model_factory(self._classifier_config),
            config,
            best_path=best_path,
            last_path=None,
            log=self._reporter.display_text,
        )
        trainer.load_best()
        self._reporter.display_text(f"Run {name}: finished earlier, evaluating its saved best checkpoint")
        row = {key: entry[key] for key in TRAIN_ROW_KEYS if key in entry}
        if self._prune_last:
            self._prune(name, ("last",))
        row.update(self._evaluate_and_prune(trainer, row, splits, config, best_path, "checkpoint", smoke))
        self._reporter.display_text()
        return row

    def _evaluate_and_prune(
        self,
        trainer: ClassifierTrainer,
        row: dict,
        splits: dict[str, EvalSplit],
        config: TrainingConfig,
        best_path: Path,
        evaluated_from: str,
        smoke: bool,
    ) -> dict:
        """Evaluate one run, log the outcome and delete ``best.pt`` only after the evidence is on disk."""
        pad_id = self._tokenizer.load_tokenizer().pad_token_id
        entry = self._model_evaluator.evaluate(
            trainer,
            row,
            splits["val"],
            splits["test"],
            pad_id,
            config.eval_batch_size,
            best_path,
            evaluated_from,
            val_pr_auc_training=row.get("best_val_pr_auc"),
            smoke=smoke,
            warn=self._reporter.display_warning,
        )
        self._reporter.display_text(
            f"  test (threshold {entry['threshold']:.2f} from val): PR-AUC={entry['pr_auc']:.4f} "
            f"F1={entry['f1']:.4f} MCC={entry['mcc']:.4f} ROC-AUC={entry['roc_auc']:.4f} | "
            f"{entry['inference_ms_per_sample']:.2f} ms/sample, "
            f"checkpoint sha256={str(entry['best_checkpoint_sha256'])[:12]}"
        )
        # best.pt is deleted only when its evidence (registry line written, scores file on disk) is safe
        scores_ok = Path(self._config.project_root, entry["scores_path"]).is_file()
        if self._prune_best and scores_ok:
            self._prune(self._run_name_of(row), ("best",))
        elif self._prune_best:
            self._reporter.display_warning(f"Scores of {entry['run_name']} not found on disk; best.pt is kept.")
        return {
            "n_test": entry["n_test"],
            "threshold": entry["threshold"],
            "test_pr_auc": entry["pr_auc"],
            "test_f1": entry["f1"],
            "test_mcc": entry["mcc"],
            "test_roc_auc": entry["roc_auc"],
            "inference_ms_per_sample": entry["inference_ms_per_sample"],
            "best_checkpoint_sha256": entry["best_checkpoint_sha256"],
        }

    def _prune(self, name: str, kinds: tuple[str, ...]) -> None:
        """Delete the checkpoints of ``kinds`` for one run and report the space that is left in use."""
        report = prune_files(checkpoint_files(self._checkpoint_dir, name, kinds), log=self._reporter.display_text)
        if report.removed:
            used = directory_size(self._checkpoint_dir) / 1024**3
            self._reporter.display_text(f"  checkpoint folder now uses {used:.2f} GB")

    def _run_name_of(self, row: dict) -> str:
        """Run name of a result row."""
        return run_name(row["model"], row["scenario"], int(row["fold"]), int(row["seed"]))

    def _load_splits(self, scenario: SplitScenario, fold: int, names: tuple[str, ...]) -> dict[str, EvalSplit]:
        """Read the tokenized parquet files of the given splits and encode ``model_input`` to token ids."""
        scenario_dir = DefectorsSplitGenerator.scenario_dir(self._input_dir, scenario, fold)
        fold_hint = f" --fold {fold}" if scenario in GROUP_KFOLD_SCENARIOS else ""
        limits = {
            "train": self._training_config.max_train_samples,
            "val": self._training_config.max_val_samples,
            "test": self._training_config.max_test_samples,
        }
        splits: dict[str, EvalSplit] = {}
        for split in names:
            path = scenario_dir / self._model_key / f"{scenario.value}_{split}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"Tokenized {split} file not found: {path}\n"
                    f"Please run the data pipeline first (with tokenization): uv run python -m software_defects "
                    f"run-pipeline --dataset {self._config.dataset_name} --scenario {scenario.value}{fold_hint}"
                )
            frame = pd.read_parquet(path, columns=["model_input", "label", "repo"])
            labels = frame["label"].to_numpy(dtype=np.int64)
            keep = self._limit_indices(labels, limits[split])
            positions = np.arange(len(frame))
            if keep is not None:
                frame, labels, positions = frame.iloc[keep], labels[keep], positions[keep]
            splits[split] = EvalSplit(
                ids=self._encode(frame["model_input"].tolist()),
                labels=labels,
                repos=frame["repo"].astype(str).to_numpy(),
                positions=positions,
            )
            self._reporter.display_text(f"Loaded {split}: {len(frame):,} rows from {path}")
        self._reporter.display_text()
        return splits

    def _encode(self, texts: list[str]) -> list[list[int]]:
        """Token ids (special tokens included, truncated to ``max_length``) without padding."""
        ids: list[list[int]] = []
        for start in range(0, len(texts), TOKENIZE_CHUNK):
            encoded = self._tokenizer.tokenize_batch(texts[start : start + TOKENIZE_CHUNK], truncation=True)
            ids.extend(encoded["input_ids"])
        return ids

    @staticmethod
    def _limit_indices(labels: np.ndarray, limit: int | None) -> np.ndarray | None:
        """Sorted indices of a stratified sample of ``limit`` rows (smoke tests); None keeps every row."""
        if limit is None or limit >= len(labels):
            return None

        # Stratified sampling to ensure both classes are represented
        unique_labels, counts = np.unique(labels, return_counts=True)
        if len(unique_labels) < 2:
            # If only one class, just take first N
            return np.arange(limit)

        # Sample proportionally from each class
        rng = np.random.default_rng(42)  # Fixed seed for reproducibility
        indices = np.arange(len(labels))
        sampled_indices = []

        for label, count in zip(unique_labels, counts, strict=False):
            label_indices = indices[labels == label]
            n_samples = max(1, int(limit * count / len(labels)))  # At least 1 per class
            sampled = rng.choice(label_indices, size=min(n_samples, len(label_indices)), replace=False)
            sampled_indices.append(sampled)

        sampled_indices = np.concatenate(sampled_indices)
        # Ensure we have exactly limit samples (may need to add more or remove excess)
        if len(sampled_indices) < limit:
            # Add more samples proportionally to reach limit
            remaining = limit - len(sampled_indices)
            for label, _count in zip(unique_labels, counts, strict=False):
                if remaining <= 0:
                    break
                label_indices = indices[labels == label]
                # Get indices not already sampled
                already_sampled = set(sampled_indices)
                available = label_indices[~np.isin(label_indices, list(already_sampled))]
                if len(available) > 0:
                    n_more = min(remaining, len(available))
                    additional = rng.choice(available, size=n_more, replace=False)
                    sampled_indices = np.concatenate([sampled_indices, additional])
                    remaining -= n_more
        elif len(sampled_indices) > limit:
            # Subsample to exactly limit
            sampled_indices = rng.choice(sampled_indices, size=limit, replace=False)

        # Sort to maintain some order consistency
        return np.sort(sampled_indices)

    @staticmethod
    def _limit(ids: list[list[int]], labels: np.ndarray, limit: int | None) -> tuple[list[list[int]], np.ndarray]:
        """Keep a stratified sample of at most ``limit`` samples (smoke tests)."""
        keep = TrainingExperiment._limit_indices(labels, limit)
        if keep is None:
            return ids, labels
        return [ids[i] for i in keep], labels[keep]

    def _run_name(self, scenario: SplitScenario, fold: int, seed: int) -> str:
        """Checkpoint stem ``[model]_[scenario][_fold<n>]_seed<s>``."""
        return run_name(self._model_key, scenario.value, fold, seed)

    def _append_registry(self, row: dict, config: TrainingConfig, history: list) -> None:
        """Append the run to the tracked registry so every number traces back to commit, seed and configuration."""
        entry = {
            **row,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_commit": self._git_commit(),
            "training_config": asdict(config),
            "classifier_config": asdict(self._classifier_config),
            "history": [record.__dict__ for record in history],
        }
        append_entry(self._registry_path, entry)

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
