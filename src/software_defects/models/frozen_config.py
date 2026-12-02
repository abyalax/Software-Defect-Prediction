"""The frozen (tuned) configuration of one model on one scenario (P4.3 and P4.6).

The file is written once by ``tune`` from the tuning registry, before any final run starts. Final runs rebuild their
configuration from it, and ``audit-protocol`` checks that every final run used exactly this configuration, that it was
frozen first, and that it still agrees with the tuning registry.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from software_defects.models.hyperparameter_space import (
    HASH_EXCLUDED_CLASSIFIER,
    Hyperparameters,
    training_config_hash,
)
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

SELECTION_METRIC = "val_pr_auc"
# Settings that are not stored in the file: they are filled in per run or per machine
RUNTIME_ONLY_TRAINING = frozenset({"seed", "max_train_samples", "max_val_samples", "max_test_samples"})


@dataclass
class FrozenConfig:
    """Tuned configuration plus the evidence it was selected from."""

    model: str
    scenario: str
    frozen_at: str
    git_commit: str | None
    hyperparameters: dict
    training_config: dict
    classifier_config: dict
    config_hash: str
    selection: dict
    trials: list[dict] = field(default_factory=list)
    # Always False: tuning reads train and validation data only. The audit refuses a file that says otherwise.
    test_data_touched: bool = False

    @staticmethod
    def build(
        model: str,
        scenario: str,
        training: TrainingConfig,
        classifier: ClassifierConfig,
        selection: dict,
        trials: list[dict],
        git_commit: str | None,
    ) -> FrozenConfig:
        """Freeze ``training``/``classifier`` (the winning trial) together with the selection evidence."""
        return FrozenConfig(
            model=model,
            scenario=scenario,
            frozen_at=datetime.now().isoformat(timespec="seconds"),
            git_commit=git_commit,
            hyperparameters=asdict(Hyperparameters.from_training_config(training)),
            training_config={k: v for k, v in asdict(training).items() if k not in RUNTIME_ONLY_TRAINING},
            classifier_config={k: v for k, v in asdict(classifier).items() if k not in HASH_EXCLUDED_CLASSIFIER},
            config_hash=training_config_hash(training, classifier),
            selection={"metric": SELECTION_METRIC, **selection},
            trials=trials,
        )

    def to_training_config(self, seed: int = 42) -> TrainingConfig:
        """Training configuration of a final run (sample limits cleared, seed set per run)."""
        return TrainingConfig(**{**self.training_config, "seed": seed})

    def to_classifier_config(self, cache_dir: str | None) -> ClassifierConfig:
        """Classifier configuration with the Hugging Face cache of this machine."""
        return ClassifierConfig(**{**self.classifier_config, "cache_dir": cache_dir})

    def recomputed_hash(self) -> str:
        """Hash of the stored settings, to detect a hand-edited file."""
        return training_config_hash(self.to_training_config(), self.to_classifier_config(None))

    def save(self, path: Path) -> Path:
        """Write the file (tracked in git)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        return path

    @staticmethod
    def load(path: Path) -> FrozenConfig:
        """Read a frozen configuration.

        Raises:
            FileNotFoundError: If the configuration was never frozen, with the command that creates it.
        """
        if not path.exists():
            raise FileNotFoundError(
                f"No frozen configuration at {path}. Tune first: uv run python -m software_defects tune "
                "--dataset <dataset> --model <model> --scenario <scenario>"
            )
        return FrozenConfig(**json.loads(path.read_text(encoding="utf-8")))
