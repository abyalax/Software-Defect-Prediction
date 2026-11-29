"""Final evaluation of one fine-tuned classifier: validation threshold, test metrics, efficiency and evidence."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from software_defects.data.defectors.evaluation import DefectEvaluator
from software_defects.models.evaluation.run_registry import append_entry, read_registry, run_name
from software_defects.models.training.length_bucket_loader import LengthBucketLoader
from software_defects.models.utils.checkpoint_pruner import sha256_file

if TYPE_CHECKING:
    from software_defects.config import DatasetConfig
    from software_defects.models.training.classifier_trainer import ClassifierTrainer

# A recomputed validation PR-AUC further than this from the training log means the checkpoint is not the best epoch
VAL_PR_AUC_TOLERANCE = 5e-3


@dataclass
class EvalSplit:
    """One split of a scenario, encoded to token ids, with what the evidence files need."""

    ids: list[list[int]]
    labels: np.ndarray
    repos: np.ndarray
    # Row position of every sample in its parquet file, so the scores can be joined back to the data later
    positions: np.ndarray


class ModelEvaluator:
    """Score the validation and test split with a trained model and write the evidence.

    The decision threshold is chosen on the validation split only. Test metrics, inference cost and the SHA-256 of
    the checkpoint go to the evaluation registry; the per-sample scores go to one parquet file per run, so confidence
    intervals, per-repository metrics and error analysis never need the model again.
    """

    def __init__(
        self,
        config: DatasetConfig,
        registry_path: Path | None = None,
        prediction_dir: Path | None = None,
        evaluator: DefectEvaluator | None = None,
    ) -> None:
        """Initialize the evaluator.

        Args:
            config: Dataset configuration.
            registry_path: Evaluation registry file (default: ``config.evaluation_registry_path``).
            prediction_dir: Directory of the per-run score files (default: ``config.prediction_dir``).
            evaluator: Metric calculator.
        """
        self._config = config
        self._registry_path = Path(registry_path) if registry_path else config.evaluation_registry_path
        self._prediction_dir = Path(prediction_dir) if prediction_dir else config.prediction_dir
        self._evaluator = evaluator or DefectEvaluator()

    @property
    def registry_path(self) -> Path:
        """Evaluation registry file."""
        return self._registry_path

    def evaluated_runs(self) -> set[str]:
        """Names of the runs that have a complete (non-smoke) evaluation entry and score file."""
        names = set()
        for entry in read_registry(self._registry_path):
            if entry.get("smoke"):
                continue
            if (self._prediction_dir / f"{entry['run_name']}.parquet").exists():
                names.add(entry["run_name"])
        return names

    def evaluate(
        self,
        trainer: ClassifierTrainer,
        run: dict,
        val: EvalSplit,
        test: EvalSplit,
        pad_id: int,
        eval_batch_size: int,
        best_path: Path | None,
        evaluated_from: str,
        val_pr_auc_training: float | None = None,
        smoke: bool = False,
        warn: Callable[[str], None] = print,
    ) -> dict:
        """Evaluate one run and append it to the evaluation registry.

        Args:
            trainer: Trainer that holds the model with the best weights loaded.
            run: ``scenario``, ``model``, ``fold`` and ``seed`` of the run (plus ``precision``, ``n_parameters``).
            val: Validation split (decides the threshold).
            test: Test split (metrics are computed here, once).
            pad_id: Padding token id of the tokenizer.
            eval_batch_size: Samples per inference batch.
            best_path: Checkpoint file the weights came from; its SHA-256 and size are recorded.
            evaluated_from: ``memory`` (weights still in the trainer) or ``checkpoint`` (loaded from disk).
            val_pr_auc_training: Best validation PR-AUC of the training log, to check the checkpoint.
            smoke: True when the run used a row-limited subset; such entries never count as results.
            warn: Callable that receives warnings.

        Returns:
            The registry entry that was written.
        """
        name = run_name(run["model"], run["scenario"], int(run["fold"]), int(run["seed"]))
        val_loader = LengthBucketLoader(val.ids, val.labels, eval_batch_size, pad_id, shuffle=False)
        test_loader = LengthBucketLoader(test.ids, test.labels, eval_batch_size, pad_id, shuffle=False)

        val_scores, val_labels, _ = trainer.predict(val_loader)
        self._sync(trainer.device)
        if trainer.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)
        start = time.perf_counter()
        test_scores, test_labels, _ = trainer.predict(test_loader)
        self._sync(trainer.device)
        inference_seconds = time.perf_counter() - start
        peak_vram = torch.cuda.max_memory_allocated(trainer.device) / 2**20 if trainer.device.type == "cuda" else None

        result = self._evaluator.calculate_metrics_with_val_threshold(val_labels, val_scores, test_labels, test_scores)
        val_pr_auc = (
            float(average_precision_score(val_labels, val_scores)) if len(np.unique(val_labels)) > 1 else float("nan")
        )
        if (
            not smoke
            and val_pr_auc_training is not None
            and abs(val_pr_auc - val_pr_auc_training) > VAL_PR_AUC_TOLERANCE
        ):
            warn(
                f"{name}: validation PR-AUC recomputed from the checkpoint is {val_pr_auc:.4f}, the training log says "
                f"{val_pr_auc_training:.4f}. Check that the checkpoint belongs to this run."
            )

        scores_path = self._write_scores(name, val, val_scores, test, test_scores)
        best_exists = best_path is not None and Path(best_path).is_file()
        entry = {
            "run_name": name,
            "scenario": run["scenario"],
            "model": run["model"],
            "fold": int(run["fold"]),
            "seed": int(run["seed"]),
            "smoke": smoke,
            "n_val": len(val.labels),
            "n_test": len(test.labels),
            "threshold": result.threshold,
            "pr_auc": result.pr_auc,
            "prevalence": result.prevalence,
            "prevalence_baseline_pr_auc": result.prevalence_baseline_pr_auc,
            "f1": result.f1,
            "mcc": result.mcc,
            "roc_auc": result.roc_auc,
            "val_pr_auc": val_pr_auc,
            "val_pr_auc_training": val_pr_auc_training,
            "inference_seconds": inference_seconds,
            "inference_ms_per_sample": 1000.0 * inference_seconds / max(len(test.labels), 1),
            "inference_peak_vram_mib": peak_vram,
            "n_parameters": run.get("n_parameters"),
            "precision": run.get("precision"),
            "device": trainer.device.type,
            "evaluated_from": evaluated_from,
            "best_checkpoint_sha256": sha256_file(Path(best_path)) if best_exists else None,
            "best_checkpoint_bytes": Path(best_path).stat().st_size if best_exists else None,
            "scores_path": self._relative(scores_path),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_commit": self._git_commit(),
        }
        append_entry(self._registry_path, entry)
        return entry

    def _write_scores(
        self, name: str, val: EvalSplit, val_scores: np.ndarray, test: EvalSplit, test_scores: np.ndarray
    ) -> Path:
        """One parquet per run with the validation and test scores (written through a temp file)."""
        frame = pd.concat(
            [
                self._score_frame("val", val, val_scores),
                self._score_frame("test", test, test_scores),
            ],
            ignore_index=True,
        )
        self._prediction_dir.mkdir(parents=True, exist_ok=True)
        path = self._prediction_dir / f"{name}.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        frame.to_parquet(temporary, index=False, compression="zstd")
        os.replace(temporary, path)
        return path

    @staticmethod
    def _score_frame(split_name: str, split: EvalSplit, scores: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "split": pd.Categorical([split_name] * len(scores), categories=["val", "test"]),
                "position": split.positions.astype(np.int64),
                "repo": pd.Categorical(split.repos),
                "label": split.labels.astype(np.int8),
                "score": scores.astype(np.float32),
            }
        )

    def _relative(self, path: Path) -> str:
        """Path relative to the project root (portable between machines), absolute when that is impossible."""
        try:
            return Path(os.path.relpath(path, self._config.project_root)).as_posix()
        except ValueError:
            return str(path)

    @staticmethod
    def _sync(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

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
