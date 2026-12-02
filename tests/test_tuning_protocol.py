"""Tests of the tuning protocol: search space, configuration hash, frozen config, overfit check and audit."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from software_defects.cli.parser import ParserArgs
from software_defects.config import DatasetConfig
from software_defects.models.frozen_config import FrozenConfig
from software_defects.models.hyperparameter_space import (
    Hyperparameters,
    HyperparameterSpace,
    registry_entry_hash,
    training_config_hash,
)
from software_defects.models.protocol_audit import OK, VIOLATION, WARNING, Finding, ProtocolAudit
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig
from software_defects.reporting.learning_curves import overfit_summary

SCENARIO = "Within_Domain_ML_DL"
CLASSIFIER = ClassifierConfig(pretrained_name="microsoft/codebert-base", gradient_checkpointing=True)
T0 = datetime(2026, 11, 28, 10, 0, 0)


def base_training(**overrides) -> TrainingConfig:
    """The default configuration of the study: micro-batch 4 x 8 accumulation, patience 2."""
    settings = {"batch_size": 4, "gradient_accumulation_steps": 8, "early_stopping_patience": 2, **overrides}
    return TrainingConfig(**settings)


def anchor() -> Hyperparameters:
    return Hyperparameters.from_training_config(base_training())


def history(val_pr: tuple[float, ...] = (0.6, 0.64, 0.63)) -> list[dict]:
    return [
        {
            "epoch": i + 1,
            "train_loss": 0.7 - 0.1 * i,
            "val_loss": 0.65,
            "val_pr_auc": v,
            "val_roc_auc": 0.7,
            "seconds": 1,
        }
        for i, v in enumerate(val_pr)
    ]


def entry(training: TrainingConfig, when: datetime, name: tuple[int, int] = (0, 42), **extra) -> dict:
    """A training-registry entry as ``TrainingExperiment`` writes it (no stage, no hash: the hash is derived)."""
    fold, seed = name
    row = {
        "scenario": SCENARIO,
        "model": "codebert",
        "fold": fold,
        "seed": seed,
        "best_val_pr_auc": 0.6,
        "best_epoch": 2,
        "epochs_run": 3,
        "train_seconds": 1.0,
        "timestamp": when.isoformat(timespec="seconds"),
        "training_config": asdict(replace(training, seed=seed)),
        "classifier_config": asdict(CLASSIFIER),
        "history": history(),
    }
    row.update(extra)
    return row


def evaluation(seed: int, when: datetime) -> dict:
    """An evaluation-registry entry (test metrics live here, never in the training registry)."""
    return {
        "run_name": f"codebert_{SCENARIO}_seed{seed}",
        "model": "codebert",
        "scenario": SCENARIO,
        "fold": 0,
        "seed": seed,
        "smoke": False,
        "threshold": 0.4,
        "pr_auc": 0.5,
        "timestamp": when.isoformat(timespec="seconds"),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def build_world(
    config: DatasetConfig, winner: int = 2, n_finals: int = 3, finals_at: datetime | None = None
) -> FrozenConfig:
    """Trial registries, frozen file, final runs and their evaluations of a consistent, protocol-abiding study."""
    trials = HyperparameterSpace.for_model("codebert").trials(anchor(), 3, "codebert")
    scores, summaries = [], []
    for index, trial in enumerate(trials):
        training = trial.hyperparameters.to_training_config(
            replace(base_training(), max_train_samples=100, max_val_samples=50)
        )
        score = 0.60 + 0.01 * (index == winner) + 0.001 * index
        row = entry(training, T0, best_val_pr_auc=score)
        write_jsonl(config.trial_registry_path("codebert", SCENARIO, trial.trial_id), [row])
        summaries.append(
            {
                "trial_id": trial.trial_id,
                "config_hash": training_config_hash(training, CLASSIFIER),
                "best_val_pr_auc": score,
            }
        )
        scores.append(score)
    best = scores.index(max(scores))
    winning = trials[best].hyperparameters.to_training_config(base_training())
    frozen = FrozenConfig.build(
        "codebert", SCENARIO, winning, CLASSIFIER, {"best_trial": trials[best].trial_id}, summaries, git_commit="abc123"
    )
    frozen.frozen_at = (T0 + timedelta(hours=1)).isoformat(timespec="seconds")
    frozen.save(config.frozen_config_path("codebert", SCENARIO))
    start = finals_at or T0 + timedelta(hours=2)
    write_jsonl(
        config.run_registry_path,
        [entry(winning, start + timedelta(hours=i), (0, 42 + i)) for i in range(n_finals)],
    )
    write_jsonl(
        config.evaluation_registry_path,
        [evaluation(42 + i, start + timedelta(hours=i, minutes=5)) for i in range(n_finals)],
    )
    return frozen


def by_rule(findings: list[Finding], rule: str) -> list[Finding]:
    return [f for f in findings if f.rule == rule]


@pytest.fixture
def cfg(tmp_path: Path) -> DatasetConfig:
    return DatasetConfig(project_root=tmp_path, dataset_name="defectors")


class TestSearchSpace:
    def test_trials_start_with_the_default_and_are_unique_and_reproducible(self) -> None:
        space = HyperparameterSpace.for_model("codebert")
        trials = space.trials(anchor(), 6, "codebert")

        assert [t.trial_id for t in trials] == [f"t{i:02d}" for i in range(6)]
        assert trials[0].hyperparameters == anchor()
        assert len({t.hyperparameters for t in trials}) == 6
        assert trials == space.trials(anchor(), 6, "codebert")
        assert trials != space.trials(anchor(), 6, "codebert", search_seed=1)

    def test_codet5_uses_larger_learning_rates(self) -> None:
        assert max(HyperparameterSpace.for_model("codet5").learning_rate) > max(
            HyperparameterSpace.for_model("codebert").learning_rate
        )

    def test_trial_count_is_capped_by_the_grid_and_validated(self) -> None:
        tiny = HyperparameterSpace((1e-5,), (32,), (3,), (0.1,), (0.01,))
        assert len(tiny.trials(Hyperparameters(2e-5, 32, 3, 0.1, 0.01), 10, "codebert")) == 2
        with pytest.raises(ValueError, match="at least 1"):
            tiny.trials(anchor(), 0, "codebert")

    def test_effective_batch_is_built_from_micro_batch_and_accumulation(self) -> None:
        config = Hyperparameters(3e-5, 64, 4, 0.06, 0.1).to_training_config(base_training())
        assert (config.batch_size, config.gradient_accumulation_steps, config.effective_batch_size) == (4, 16, 64)
        assert (config.learning_rate, config.epochs) == (3e-5, 4)
        with pytest.raises(ValueError, match="multiple"):
            Hyperparameters(3e-5, 16, 4, 0.06, 0.1).to_training_config(TrainingConfig(batch_size=6))


class TestConfigHash:
    def test_hash_ignores_seed_sample_limits_cache_and_the_micro_batch_split(self) -> None:
        base = training_config_hash(base_training(), CLASSIFIER)
        other = replace(base_training(), seed=7, max_train_samples=10, checkpoint_every_updates=5, batch_size=8)
        other = replace(other, gradient_accumulation_steps=4)
        assert training_config_hash(other, replace(CLASSIFIER, cache_dir="/elsewhere")) == base

    def test_hash_changes_with_a_tuned_value(self) -> None:
        assert training_config_hash(base_training(learning_rate=3e-5), CLASSIFIER) != training_config_hash(
            base_training(), CLASSIFIER
        )

    def test_inert_patience_equals_no_early_stopping_but_an_active_one_does_not(self) -> None:
        none = training_config_hash(replace(base_training(), early_stopping_patience=None), CLASSIFIER)
        assert training_config_hash(base_training(), CLASSIFIER) == none  # 3 epochs, patience 2: can never fire
        assert training_config_hash(base_training(epochs=4), CLASSIFIER) != training_config_hash(
            replace(base_training(epochs=4), early_stopping_patience=None), CLASSIFIER
        )

    def test_old_registry_entries_without_hash_or_new_fields_hash_like_the_default(self) -> None:
        old_training = {
            k: v
            for k, v in asdict(base_training()).items()
            if k not in ("early_stopping_patience", "early_stopping_min_delta", "checkpoint_every_updates")
        }
        old = {"training_config": old_training, "classifier_config": asdict(CLASSIFIER)}
        assert registry_entry_hash(old) == training_config_hash(base_training(), CLASSIFIER)


class TestFrozenConfig:
    def test_round_trip_rebuilds_the_exact_configuration(self, cfg: DatasetConfig) -> None:
        frozen = build_world(cfg)
        loaded = FrozenConfig.load(cfg.frozen_config_path("codebert", SCENARIO))

        assert loaded.recomputed_hash() == loaded.config_hash == frozen.config_hash
        training = loaded.to_training_config(seed=43)
        assert (training.seed, training.max_train_samples, training.early_stopping_patience) == (43, None, 2)
        assert loaded.to_classifier_config("/cache").cache_dir == "/cache"
        assert loaded.test_data_touched is False

    def test_missing_file_names_the_command_that_creates_it(self, cfg: DatasetConfig) -> None:
        with pytest.raises(FileNotFoundError, match="software_defects tune"):
            FrozenConfig.load(cfg.frozen_config_path("codebert", SCENARIO))


class TestOverfitSummary:
    def test_flags_validation_loss_rising_while_train_loss_falls(self) -> None:
        rows = [
            {"epoch": 1, "train_loss": 0.6, "val_loss": 0.60, "val_pr_auc": 0.6},
            {"epoch": 2, "train_loss": 0.4, "val_loss": 0.58, "val_pr_auc": 0.64},
            {"epoch": 3, "train_loss": 0.2, "val_loss": 0.75, "val_pr_auc": 0.62},
        ]
        summary = overfit_summary(rows)
        assert summary["status"] == "overfit"
        assert (summary["best_epoch"], summary["min_val_loss_epoch"]) == (2, 2)

    def test_healthy_and_short_runs(self) -> None:
        healthy = [
            {"epoch": i, "train_loss": 0.7 - 0.1 * i, "val_loss": 0.7 - 0.08 * i, "val_pr_auc": 0.5 + i / 10}
            for i in (1, 2, 3)
        ]
        assert overfit_summary(healthy)["status"] == "ok"
        assert overfit_summary(healthy[:2])["status"] == "short"
        assert overfit_summary([])["status"] == "short"

    def test_nan_pr_auc_never_wins_best_epoch(self) -> None:
        rows = [
            {"epoch": 1, "train_loss": 0.6, "val_loss": 0.6, "val_pr_auc": float("nan")},
            {"epoch": 2, "train_loss": 0.5, "val_loss": 0.6, "val_pr_auc": 0.5},
        ]
        assert overfit_summary(rows)["best_epoch"] == 2


class TestProtocolAudit:
    def audit(self, cfg: DatasetConfig) -> list[Finding]:
        return ProtocolAudit(cfg).run()

    def test_a_consistent_study_passes_every_rule(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        findings = self.audit(cfg)

        assert not [f for f in findings if f.severity == VIOLATION]
        for rule in ("R2", "R4", "R5", "R6", "R7", "R8", "R9", "R10"):
            assert by_rule(findings, rule)[0].severity == OK, rule

    def test_report_is_saved_and_counts_violations(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        audit = ProtocolAudit(cfg)
        report = audit.save(audit.run())
        assert report["passed"] is True
        assert json.loads(cfg.protocol_audit_path.read_text())["n_violations"] == 0

    def test_nothing_to_audit_is_a_warning(self, cfg: DatasetConfig) -> None:
        findings = self.audit(cfg)
        assert [f.rule for f in findings if f.severity != OK] == ["R0"]

    def test_runs_without_a_frozen_configuration_are_pre_tuning_runs(self, cfg: DatasetConfig) -> None:
        write_jsonl(cfg.run_registry_path, [entry(base_training(), T0), entry(base_training(), T0, (0, 43))])
        finding = by_rule(self.audit(cfg), "R1")[0]
        assert finding.severity == WARNING and "2 pre-tuning runs" in finding.message

    def test_older_runs_with_the_frozen_configuration_are_adopted_and_their_early_test_is_disclosed(
        self, cfg: DatasetConfig
    ) -> None:
        build_world(cfg, winner=0, finals_at=T0 - timedelta(days=3))  # default won; its runs predate the freeze
        findings = self.audit(cfg)

        assert "adopted" in by_rule(findings, "R4")[0].message
        assert by_rule(findings, "R4")[0].severity == OK
        assert by_rule(findings, "R9")[0].severity == OK
        r10 = by_rule(findings, "R10")[0]
        assert r10.severity == WARNING and "predate the freeze" in r10.message
        assert not [f for f in findings if f.severity == VIOLATION]

    def test_older_runs_with_another_configuration_are_superseded_not_a_violation(self, cfg: DatasetConfig) -> None:
        build_world(cfg, winner=2, n_finals=0)  # a tuned configuration won
        write_jsonl(cfg.run_registry_path, [entry(base_training(), T0 - timedelta(days=3), (0, 42))])
        finding = by_rule(self.audit(cfg), "R4")[0]
        assert finding.severity == WARNING and "superseded" in finding.message

    def test_a_run_after_the_freeze_with_another_configuration_violates_r4(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        rows = read_jsonl(cfg.run_registry_path)
        rows.append(entry(base_training(learning_rate=9e-5), T0 + timedelta(hours=9), (0, 50)))
        write_jsonl(cfg.run_registry_path, rows)
        assert by_rule(self.audit(cfg), "R4")[0].severity == VIOLATION

    def test_a_hand_edited_winner_violates_r5(self, cfg: DatasetConfig) -> None:
        frozen = build_world(cfg)
        frozen.selection["best_trial"] = "t00"
        frozen.save(cfg.frozen_config_path("codebert", SCENARIO))
        assert by_rule(self.audit(cfg), "R5")[0].severity == VIOLATION

    def test_hand_edited_hyperparameters_violate_the_integrity_check(self, cfg: DatasetConfig) -> None:
        frozen = build_world(cfg)
        frozen.training_config["learning_rate"] = 1e-3
        frozen.save(cfg.frozen_config_path("codebert", SCENARIO))
        assert by_rule(self.audit(cfg), "R2")[0].severity == VIOLATION

    def test_trials_with_different_budgets_violate_r6(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        path = cfg.trial_registry_path("codebert", SCENARIO, "t01")
        rows = read_jsonl(path)
        rows[0]["training_config"]["max_train_samples"] = 999
        write_jsonl(path, rows)
        assert by_rule(self.audit(cfg), "R6")[0].severity == VIOLATION

    def test_a_trial_finished_after_the_freeze_violates_r7(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        path = cfg.trial_registry_path("codebert", SCENARIO, "t00")
        rows = read_jsonl(path)
        rows[0]["timestamp"] = (T0 + timedelta(hours=3)).isoformat(timespec="seconds")
        write_jsonl(path, rows)
        assert by_rule(self.audit(cfg), "R7")[0].severity == VIOLATION

    def test_a_test_metric_in_the_training_registry_violates_r8(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        rows = read_jsonl(cfg.run_registry_path)
        rows[0]["test_pr_auc"] = 0.9
        write_jsonl(cfg.run_registry_path, rows)
        assert by_rule(self.audit(cfg), "R8")[0].severity == VIOLATION

    def test_incomplete_campaign_is_only_a_warning(self, cfg: DatasetConfig) -> None:
        build_world(cfg, n_finals=2)
        findings = self.audit(cfg)
        assert by_rule(findings, "R9")[0].severity == WARNING
        assert not [f for f in findings if f.severity == VIOLATION]

    def test_smoke_runs_are_ignored(self, cfg: DatasetConfig) -> None:
        build_world(cfg)
        rows = read_jsonl(cfg.run_registry_path)
        rows.append(
            entry(replace(base_training(learning_rate=9e-5), max_train_samples=10), T0 + timedelta(days=1), (0, 77))
        )
        write_jsonl(cfg.run_registry_path, rows)
        assert not [f for f in self.audit(cfg) if f.severity == VIOLATION]


class TestCommandLine:
    @pytest.mark.parametrize("command", ["tune", "finetune-all", "audit-protocol", "learning-curves"])
    def test_commands_parse(self, command: str) -> None:
        args = ParserArgs.build_parser().parse_args([command, "--dataset", "defectors"])
        assert args.command == command

    def test_tune_defaults_and_overrides(self) -> None:
        parse = ParserArgs.build_parser().parse_args
        args = parse(["tune", "--dataset", "defectors", "--batch-size", "4", "--grad-accum", "8", "--n-trials", "3"])
        assert (args.model, args.n_trials, args.patience, args.tune_train_samples) == ("all", 3, 2, 15000)
        assert (args.batch_size, args.grad_accum) == (4, 8)

    def test_finetune_all_accepts_a_single_scenario_and_fold(self) -> None:
        args = ParserArgs.build_parser().parse_args(
            ["finetune-all", "--dataset", "d", "--scenario", "Group_KFold_ML_DL", "--fold", "3", "--max-hours", "8"]
        )
        assert (args.scenario, args.fold, args.max_hours) == ("Group_KFold_ML_DL", 3, 8.0)
