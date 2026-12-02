"""Hyperparameter search space, trial sampling, configuration hash and budget estimate (P4.2).

Only five hyperparameters are tuned (learning rate, effective batch size, epochs, warmup ratio and weight decay).
Everything else (micro-batch size, precision, class weight, max length, early-stopping rule) is a fixed setting that
the tuning and the final runs share. The candidate list of a model is the same for every scenario, so the
per-scenario winners are comparable, and it is fully determined by ``search_seed``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING

import pandas as pd

from software_defects.models.evaluation.run_registry import read_registry
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

if TYPE_CHECKING:
    from software_defects.config import DatasetConfig

# Fields that never change which configuration a run belongs to (they only size, label or checkpoint a run).
# The micro-batch size and the accumulation steps are hardware-driven: only their product, the effective batch size,
# is a hyperparameter, so the hash uses that product instead.
HASH_EXCLUDED_TRAINING = frozenset(
    {
        "seed",
        "max_train_samples",
        "max_val_samples",
        "max_test_samples",
        "log_every",
        "eval_batch_size",
        "checkpoint_every_updates",
        "batch_size",
        "gradient_accumulation_steps",
    }
)
HASH_EXCLUDED_CLASSIFIER = frozenset({"cache_dir"})
DEFAULT_SEARCH_SEED = 2026
DEFAULT_PATIENCE = 2
# Seeds of the final runs: 3 for the five non-fold scenarios, 2 per fold for each Group K-Fold scenario.
# Keep in sync with experiments/training_experiment.py (a test checks it).
DEFAULT_SEEDS_PER_RUN = 3
DEFAULT_SEEDS_PER_FOLD = 2


@dataclass(frozen=True)
class Hyperparameters:
    """The five tuned hyperparameters."""

    learning_rate: float
    effective_batch_size: int
    epochs: int
    warmup_ratio: float
    weight_decay: float

    def to_training_config(self, base: TrainingConfig) -> TrainingConfig:
        """Apply the tuned values to the fixed settings of ``base``.

        The micro-batch size stays the hardware-driven value of ``base``; gradient accumulation makes up the rest.

        Raises:
            ValueError: If the effective batch size is not a multiple of the micro-batch size.
        """
        if self.effective_batch_size % base.batch_size != 0:
            raise ValueError(
                f"effective batch size {self.effective_batch_size} is not a multiple of the micro-batch size "
                f"{base.batch_size}; pick a micro-batch size that divides {self.effective_batch_size}"
            )
        return replace(
            base,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,
            gradient_accumulation_steps=self.effective_batch_size // base.batch_size,
        )

    @staticmethod
    def from_training_config(config: TrainingConfig) -> Hyperparameters:
        """Read the tuned values back from a training configuration."""
        return Hyperparameters(
            learning_rate=config.learning_rate,
            effective_batch_size=config.effective_batch_size,
            epochs=config.epochs,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
        )


@dataclass(frozen=True)
class Trial:
    """One candidate configuration of the search."""

    trial_id: str
    hyperparameters: Hyperparameters


@dataclass(frozen=True)
class HyperparameterSpace:
    """Discrete grid per hyperparameter; trials are a seeded random subset of its product."""

    learning_rate: tuple[float, ...] = (1e-5, 2e-5, 3e-5, 5e-5)
    effective_batch_size: tuple[int, ...] = (16, 32, 64)
    epochs: tuple[int, ...] = (3, 4, 5)
    warmup_ratio: tuple[float, ...] = (0.06, 0.1, 0.2)
    weight_decay: tuple[float, ...] = (0.0, 0.01, 0.1)

    @staticmethod
    def for_model(model_key: str) -> HyperparameterSpace:
        """Search space of a model: T5 encoder-decoders usually need larger learning rates than RoBERTa encoders."""
        if model_key == "codet5":
            return HyperparameterSpace(learning_rate=(3e-5, 5e-5, 1e-4, 2e-4))
        return HyperparameterSpace()

    def grid(self) -> list[Hyperparameters]:
        """Every combination, in a fixed order."""
        return [
            Hyperparameters(lr, batch, epochs, warmup, decay)
            for lr, batch, epochs, warmup, decay in itertools.product(
                self.learning_rate, self.effective_batch_size, self.epochs, self.warmup_ratio, self.weight_decay
            )
        ]

    def trials(
        self, anchor: Hyperparameters, n_trials: int, model_key: str, search_seed: int = DEFAULT_SEARCH_SEED
    ) -> list[Trial]:
        """The candidate list: the anchor (the default configuration) plus ``n_trials - 1`` random grid points.

        Args:
            anchor: Default configuration; always trial ``t00`` so that tuning can only match or beat the default.
            n_trials: Total number of trials (at least 1).
            model_key: Model the list is for (part of the random seed).
            search_seed: Seed of the random draw.

        Returns:
            ``n_trials`` trials with ids ``t00``, ``t01``, ... (fewer if the grid is smaller).
        """
        if n_trials < 1:
            raise ValueError("n_trials must be at least 1")
        pool = [point for point in self.grid() if point != anchor]
        drawn = random.Random(f"{search_seed}:{model_key}").sample(pool, min(n_trials - 1, len(pool)))
        return [Trial(f"t{index:02d}", point) for index, point in enumerate([anchor, *drawn])]


def training_config_hash(training: TrainingConfig, classifier: ClassifierConfig) -> str:
    """Short hash of the settings that define a configuration.

    Excluded: seed, sample limits, logging, checkpoint cadence and the cache path. The micro-batch size and the
    accumulation steps are replaced by their product. An early-stopping patience that can never fire (it needs
    ``epochs >= patience + 2``) is treated as no early stopping, so a run trained without early stopping and a run of
    the same configuration with an inert patience hash the same: they are the same training.
    """
    training_part = {k: v for k, v in asdict(training).items() if k not in HASH_EXCLUDED_TRAINING}
    training_part["effective_batch_size"] = training.effective_batch_size
    patience = training.early_stopping_patience
    if patience is not None and training.epochs <= patience + 1:
        training_part["early_stopping_patience"] = None
    payload = {
        "training": training_part,
        "classifier": {k: v for k, v in asdict(classifier).items() if k not in HASH_EXCLUDED_CLASSIFIER},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def registry_entry_hash(entry: dict) -> str:
    """Configuration hash of a registry entry, also for entries written before ``config_hash`` existed.

    Old entries record their full ``training_config`` and ``classifier_config``; settings added to the code later
    (early stopping) take their defaults, which are the behaviour those runs had.
    """
    if entry.get("config_hash"):
        return entry["config_hash"]
    training_fields = {f.name for f in fields(TrainingConfig)}
    classifier_fields = {f.name for f in fields(ClassifierConfig)}
    training = TrainingConfig(**{k: v for k, v in entry["training_config"].items() if k in training_fields})
    classifier = ClassifierConfig(**{k: v for k, v in entry["classifier_config"].items() if k in classifier_fields})
    return training_config_hash(training, classifier)


def manifest_split_sizes(config: DatasetConfig) -> dict[str, tuple[int, int, int]]:
    """Mean train/val samples and manifest count per scenario, read from the stored split manifests."""
    directory = config.split_manifest_dir
    index_path = directory / "index.json"
    if not index_path.exists():
        return {}
    sizes: dict[str, list[int]] = {}
    for entry in json.loads(index_path.read_text())["entries"]:
        splits = json.loads((directory / entry["path"]).read_text())["contract"]["splits"]
        total = sizes.setdefault(entry["scenario"], [0, 0, 0])
        total[0] += splits["train"]["samples"]
        total[1] += splits["val"]["samples"]
        total[2] += 1
    return {name: (round(t / n), round(v / n), n) for name, (t, v, n) in sizes.items()}


def benchmark_rates(config: DatasetConfig, report_class_name: str) -> tuple[float, float] | None:
    """Best (train, inference) samples/s of the newest ``benchmark-model`` run of a model; None without one."""
    root = config.artifacts_dir / "report" / config.dataset_name / "model_benchmark" / report_class_name
    files = sorted(root.glob("*/benchmark_results.csv")) if root.exists() else []
    if not files:
        return None
    frame = pd.read_csv(files[-1])
    fitted = frame[~frame["oom"].astype(bool)]
    if fitted.empty:
        return None
    return float(fitted["train_samples_per_second"].max()), float(fitted["inference_samples_per_second"].max())


def estimate_hours(
    epochs: int, n_train: int, n_val: int, rates: tuple[float, float] | None, runs: int = 1
) -> float | None:
    """Upper-bound hours of ``runs`` training runs (early stopping can only make them shorter)."""
    if rates is None:
        return None
    train_rate, infer_rate = rates
    seconds = runs * epochs * (n_train / train_rate + n_val / infer_rate)
    return seconds / 3600


def load_trial_entries(config: DatasetConfig, model_key: str, scenario: str) -> list[dict]:
    """Entries of every tuning trial of a (model, scenario), each tagged with its ``trial_id`` (file order)."""
    entries = []
    for path in sorted(config.tuning_dir.glob(f"trials/{model_key}_{scenario}_t*.jsonl")):
        trial_id = path.stem.rsplit("_", 1)[1]
        entries.extend({**entry, "trial_id": trial_id} for entry in read_registry(path))
    return entries
