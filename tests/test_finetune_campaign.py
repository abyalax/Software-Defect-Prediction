"""Tests of early stopping, the resume guard, the fine-tuning campaign and tuning (tiny random models, offline)."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from transformers import AutoTokenizer  # noqa: E402

from software_defects.config import DatasetConfig  # noqa: E402
from software_defects.data.defectors.pipeline import DefectorsDataPipeline  # noqa: E402
from software_defects.data.defectors.split_generator import SplitScenario  # noqa: E402
from software_defects.data.defectors.tokenizer import DefectorsTokenizer  # noqa: E402
from software_defects.models.evaluation.run_registry import read_registry  # noqa: E402
from software_defects.models.experiments import training_experiment as experiment_module  # noqa: E402
from software_defects.models.finetune_campaign import FineTuningCampaign  # noqa: E402
from software_defects.models.frozen_config import FrozenConfig  # noqa: E402
from software_defects.models.hyperparameter_space import DEFAULT_SEEDS_PER_FOLD, DEFAULT_SEEDS_PER_RUN  # noqa: E402
from software_defects.models.hyperparameter_tuning import HyperparameterTuner  # noqa: E402
from software_defects.models.protocol_audit import VIOLATION, ProtocolAudit  # noqa: E402
from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig  # noqa: E402
from software_defects.models.training.classifier_trainer import ClassifierTrainer  # noqa: E402
from tests.conftest import write_raw_jit  # noqa: E402
from tests.test_training import build_codebert, loaders  # noqa: E402
from tests.test_tuning_protocol import (  # noqa: E402
    SCENARIO,
    T0,
    base_training,
    build_world,
    entry,
    write_jsonl,
)

WITHIN_ML = SplitScenario.WITHIN_DOMAIN_ML_DL


def tiny_trainer(tmp_path: Path, signature: str | None = None, accept_unsigned: bool = False, **overrides):
    torch.manual_seed(0)
    settings = {"epochs": 4, "batch_size": 8, "gradient_accumulation_steps": 2, "learning_rate": 5e-3, **overrides}
    return ClassifierTrainer(
        build_codebert(ClassifierConfig(pretrained_name="unused")),
        TrainingConfig(**settings),
        torch.device("cpu"),
        tmp_path / "m_best.pt",
        tmp_path / "m_last.pt",
        log=lambda _: None,
        run_signature=signature,
        accept_unsigned=accept_unsigned,
    )


def test_seed_constants_agree_with_the_experiment() -> None:
    assert (DEFAULT_SEEDS_PER_RUN, DEFAULT_SEEDS_PER_FOLD) == (
        experiment_module.DEFAULT_SEEDS_PER_RUN,
        experiment_module.DEFAULT_SEEDS_PER_FOLD,
    )


class TestEarlyStopping:
    def test_run_stops_when_validation_pr_auc_stops_improving(self, tmp_path: Path) -> None:
        train, val, labels = loaders()
        # learning rate 0: the weights never change, so epoch 2 cannot beat epoch 1
        result = tiny_trainer(tmp_path, learning_rate=0.0, early_stopping_patience=1).fit(train, val, labels)

        assert result.epochs_run == 2 and result.stopped_early
        assert result.best_epoch == 1 and len(result.history) == 2

    def test_without_patience_every_epoch_runs(self, tmp_path: Path) -> None:
        train, val, labels = loaders()
        result = tiny_trainer(tmp_path, learning_rate=0.0, epochs=3).fit(train, val, labels)
        assert result.epochs_run == 3 and not result.stopped_early

    def test_resume_of_an_early_stopped_run_does_not_train_again(self, tmp_path: Path) -> None:
        train, val, labels = loaders()
        tiny_trainer(tmp_path, learning_rate=0.0, early_stopping_patience=1).fit(train, val, labels)

        again = tiny_trainer(tmp_path, learning_rate=0.0, early_stopping_patience=1).fit(
            train, val, labels, resume=True
        )

        assert again.resumed_from_epoch == 2 and again.epochs_run == 2 and again.stopped_early


class TestResumeSignature:
    def test_checkpoint_of_another_configuration_is_ignored(self, tmp_path: Path) -> None:
        train, val, labels = loaders()
        tiny_trainer(tmp_path, signature="config-a:42", epochs=1).fit(train, val, labels)

        foreign = tiny_trainer(tmp_path, signature="config-b:42", epochs=1).fit(train, val, labels, resume=True)
        assert foreign.resumed_from_epoch is None

        own = tiny_trainer(tmp_path, signature="config-b:42", epochs=1).fit(train, val, labels, resume=True)
        assert own.resumed_from_epoch == 1

    def test_unsigned_checkpoints_resume_only_when_accepted(self, tmp_path: Path) -> None:
        train, val, labels = loaders()
        tiny_trainer(tmp_path, signature=None, epochs=1).fit(train, val, labels)  # an old checkpoint: no signature

        strict = tiny_trainer(tmp_path, signature="config-a:42", epochs=1).fit(train, val, labels, resume=True)
        assert strict.resumed_from_epoch is None

        tiny_trainer(tmp_path, signature=None, epochs=1).fit(train, val, labels)
        lenient = tiny_trainer(tmp_path, signature="config-a:42", accept_unsigned=True, epochs=1).fit(
            train, val, labels, resume=True
        )
        assert lenient.resumed_from_epoch == 1


def mark_evaluated(config: DatasetConfig, seeds: list[int]) -> None:
    """Pretend these runs have score files, the way ``ModelEvaluator.evaluated_runs`` recognises evaluated runs."""
    config.prediction_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        (config.prediction_dir / f"codebert_{SCENARIO}_seed{seed}.parquet").touch()


class TestCampaignPlanAndAdoption:
    def test_plan_has_the_70_runs_of_the_protocol(self, config: DatasetConfig) -> None:
        plan = FineTuningCampaign(config, config.processed_dir).planned_runs()
        assert len(plan) == 70
        assert sum(run.model == "codebert" for run in plan) == 35
        kfold = [r for r in plan if r.model == "codet5" and r.scenario == SplitScenario.GROUP_KFOLD_NON_ML]
        assert sorted({(r.fold, r.seed) for r in kfold}) == [(f, s) for f in range(5) for s in (42, 43)]

    def test_fold_option_limits_the_kfold_runs(self, config: DatasetConfig) -> None:
        campaign = FineTuningCampaign(
            config, config.processed_dir, models=["codebert"], scenarios=[SplitScenario.GROUP_KFOLD_ML_DL], fold=3
        )
        assert [(r.fold, r.seed) for r in campaign.planned_runs()] == [(3, 42), (3, 43)]
        with pytest.raises(ValueError, match="--fold"):
            FineTuningCampaign(config, config.processed_dir, scenarios=[WITHIN_ML], fold=1)

    def test_only_evaluated_runs_with_the_frozen_configuration_count_as_finished(self, config: DatasetConfig) -> None:
        build_world(config, winner=0, finals_at=T0 - timedelta(days=2))  # default won; 3 older runs, seeds 42 to 44
        rows = read_registry(config.run_registry_path)
        rows.append(entry(base_training(learning_rate=9e-5), T0 - timedelta(days=2), (0, 45)))  # other configuration
        write_jsonl(config.run_registry_path, rows)
        mark_evaluated(config, [42, 43, 45])  # seed 44 was trained but never evaluated
        campaign = FineTuningCampaign(config, config.processed_dir, models=["codebert"], scenarios=[WITHIN_ML])

        evaluated = {entry_["run_name"] for entry_ in read_registry(config.evaluation_registry_path)}
        assert evaluated == {f"codebert_{SCENARIO}_seed{s}" for s in (42, 43, 44)}
        finished = campaign.finished_runs()

        assert finished == {f"codebert_{SCENARIO}_seed{s}": "adopted" for s in (42, 43)}
        status = campaign.status().iloc[0]
        assert (status["planned"], status["done"], status["adopted"], status["pending"]) == (3, 2, 2, 1)

    def test_runs_trained_after_the_freeze_are_final(self, config: DatasetConfig) -> None:
        build_world(config, winner=2)
        mark_evaluated(config, [42, 43, 44])
        campaign = FineTuningCampaign(config, config.processed_dir, models=["codebert"], scenarios=[WITHIN_ML])
        assert set(campaign.finished_runs().values()) == {"final"}
        assert campaign.status().iloc[0]["pending"] == 0

    def test_without_a_frozen_configuration_nothing_trains(self, config: DatasetConfig) -> None:
        campaign = FineTuningCampaign(config, config.processed_dir, models=["codebert"], scenarios=[WITHIN_ML])
        with pytest.raises(FileNotFoundError, match="tune"):
            campaign.run()


def test_tune_freeze_finetune_and_audit_end_to_end(
    config: DatasetConfig, project_root: Path, synthetic_jit, monkeypatch, roberta_like_tokenizer
) -> None:
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: roberta_like_tokenizer)
    config = replace(config, tokenizer_max_length=96)
    write_raw_jit(project_root, synthetic_jit)
    out = config.processed_dir
    DefectorsDataPipeline(config).run_pipeline(WITHIN_ML, output_dir=out, tokenize=True)
    tokenizer = DefectorsTokenizer(config, max_length=96)
    tokenizer._tokenizer = roberta_like_tokenizer
    quiet = {"model_factory": build_codebert, "tokenizer": tokenizer, "log": lambda _: None}

    # P4.2 to P4.4: two trials on a subsample, the winner is frozen, trial checkpoints are removed
    base = TrainingConfig(
        epochs=2,
        batch_size=4,
        gradient_accumulation_steps=2,
        max_length=96,
        precision="fp32",
        early_stopping_patience=1,
    )
    tuner = HyperparameterTuner(
        config,
        "codebert",
        out,
        base,
        ClassifierConfig(pretrained_name="unused"),
        n_trials=2,
        tune_train_samples=24,
        tune_val_samples=12,
        **quiet,
    )
    frozen = tuner.run(WITHIN_ML)

    assert config.frozen_config_path("codebert", SCENARIO).exists()
    assert [len(read_registry(config.trial_registry_path("codebert", SCENARIO, f"t0{i}"))) for i in (0, 1)] == [1, 1]
    assert frozen.selection["best_trial"] in {"t00", "t01"}
    assert "max_train_samples" not in frozen.training_config
    assert not list(config.tuning_checkpoint_dir.glob("**/*.pt"))
    assert not config.evaluation_registry_path.exists()  # tuning never evaluates on test
    assert FrozenConfig.load(config.frozen_config_path("codebert", SCENARIO)).recomputed_hash() == frozen.config_hash
    tuner.run(WITHIN_ML)  # frozen already: nothing is trained again
    assert len(read_registry(config.trial_registry_path("codebert", SCENARIO, "t00"))) == 1

    # P3.11: two seeds with the frozen configuration: train, evaluate on test, prune; a rerun does nothing
    campaign = FineTuningCampaign(config, out, models=["codebert"], scenarios=[WITHIN_ML], seeds=[1, 2], **quiet)
    rows = campaign.run()

    assert len(rows) == 2 and rows["test_pr_auc"].notna().all()
    assert len(read_registry(config.run_registry_path)) == 2
    assert len(read_registry(config.evaluation_registry_path)) == 2
    assert not list(config.model_dir.glob("*.pt"))  # last.pt and best.pt are pruned once the evidence is saved
    assert campaign.run().empty
    assert campaign.status().iloc[0]["pending"] == 0

    # P4.6: nothing violates the protocol (only two of the three protocol seeds ran: a warning)
    findings = ProtocolAudit(config).run()
    assert not [f for f in findings if f.severity == VIOLATION], [f for f in findings if f.severity == VIOLATION]
