"""Train -> evaluate -> prune pipeline, resumability, and the final results report (tiny random models, offline)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from transformers import AutoTokenizer  # noqa: E402

from software_defects.cli.parser import ParserArgs  # noqa: E402
from software_defects.config import DatasetConfig  # noqa: E402
from software_defects.data.defectors.evaluation import DefectEvaluator  # noqa: E402
from software_defects.data.defectors.pipeline import DefectorsDataPipeline  # noqa: E402
from software_defects.data.defectors.split_generator import SplitScenario  # noqa: E402
from software_defects.data.defectors.tokenizer import DefectorsTokenizer  # noqa: E402
from software_defects.models.evaluation.model_evaluator import ModelEvaluator  # noqa: E402
from software_defects.models.evaluation.results_report import ResultsReport  # noqa: E402
from software_defects.models.evaluation.run_registry import read_registry  # noqa: E402
from software_defects.models.experiments.training_experiment import TrainingExperiment  # noqa: E402
from software_defects.models.training.classifier_config import TrainingConfig  # noqa: E402
from software_defects.models.utils.checkpoint_pruner import checkpoint_files, prune_files, sha256_file  # noqa: E402
from tests.conftest import make_synthetic_jit, write_raw_jit  # noqa: E402
from tests.test_training import build_codebert  # noqa: E402

SCENARIO = SplitScenario.WITHIN_DOMAIN_ML_DL
NAME = "codebert_Within_Domain_ML_DL_seed{seed}"


@pytest.fixture
def env(config: DatasetConfig, project_root: Path, monkeypatch, roberta_like_tokenizer) -> dict:
    """Tokenized Within_Domain_ML_DL scenario of a small synthetic dataset, plus an offline tokenizer wrapper."""
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: roberta_like_tokenizer)
    config = replace(config, tokenizer_max_length=96)
    write_raw_jit(project_root, make_synthetic_jit(rows_per_repo=20))
    out = config.processed_dir
    DefectorsDataPipeline(config).run_pipeline(SCENARIO, output_dir=out, tokenize=True)
    tokenizer = DefectorsTokenizer(config, max_length=96)
    tokenizer._tokenizer = roberta_like_tokenizer
    return {"config": config, "out": out, "tokenizer": tokenizer}


def training_config(**overrides) -> TrainingConfig:
    values = {
        "epochs": 1, "batch_size": 4, "gradient_accumulation_steps": 2, "max_length": 96, "precision": "fp32",
        "learning_rate": 5e-3,
    }  # fmt: skip
    return TrainingConfig(**{**values, **overrides})


def experiment(env: dict, **kwargs) -> TrainingExperiment:
    config = kwargs.pop("training_config", None) or training_config()
    return TrainingExperiment(
        env["config"], "codebert", env["out"], training_config=config, model_factory=build_codebert,
        tokenizer=env["tokenizer"], **kwargs,
    )  # fmt: skip


def files(config: DatasetConfig) -> set[str]:
    return {path.name for path in config.model_dir.iterdir()} if config.model_dir.exists() else set()


class TestTrainEvaluatePrune:
    def test_default_run_evaluates_saves_evidence_and_leaves_no_checkpoint(self, env: dict) -> None:
        config = env["config"]

        results = experiment(env).run(SCENARIO, seeds=[1])

        assert files(config) == set()  # last.pt pruned after the run, best.pt after its evaluation
        row = results.iloc[0]
        assert 0.0 <= row["test_pr_auc"] <= 1.0 and len(row["best_checkpoint_sha256"]) == 64
        (entry,) = read_registry(config.evaluation_registry_path)
        assert entry["run_name"] == NAME.format(seed=1) and entry["evaluated_from"] == "memory"
        assert entry["smoke"] is False and entry["n_test"] > 0 and entry["inference_ms_per_sample"] > 0
        scores = pd.read_parquet(config.project_root / entry["scores_path"])
        assert set(scores["split"].astype(str)) == {"val", "test"}
        assert (scores["split"] == "test").sum() == entry["n_test"]
        assert list(scores.columns) == ["split", "position", "repo", "label", "score"]

    def test_the_saved_scores_are_enough_to_recompute_the_test_metrics(self, env: dict) -> None:
        config = env["config"]
        experiment(env).run(SCENARIO, seeds=[1])
        (entry,) = read_registry(config.evaluation_registry_path)
        scores = pd.read_parquet(config.project_root / entry["scores_path"])
        val, test = (scores[scores["split"] == name] for name in ("val", "test"))

        again = DefectEvaluator().calculate_metrics_with_val_threshold(
            val["label"], val["score"], test["label"], test["score"]
        )

        assert again.threshold == pytest.approx(entry["threshold"])
        # scores are stored as float32, so allow rounding noise
        for metric in ("pr_auc", "f1", "mcc", "roc_auc"):
            assert getattr(again, metric) == pytest.approx(entry[metric], abs=1e-3)

    def test_without_evaluation_best_is_kept_and_last_is_pruned(self, env: dict) -> None:
        results = experiment(env, evaluate=False).run(SCENARIO, seeds=[1])

        assert files(env["config"]) == {f"{NAME.format(seed=1)}_best.pt"}
        assert "test_pr_auc" not in results.columns
        assert not env["config"].evaluation_registry_path.exists()

    def test_keep_flags_keep_both_checkpoints(self, env: dict) -> None:
        experiment(env, prune_last=False, prune_best=False).run(SCENARIO, seeds=[1])

        assert files(env["config"]) == {f"{NAME.format(seed=1)}_best.pt", f"{NAME.format(seed=1)}_last.pt"}

    def test_best_is_kept_when_its_scores_are_missing(self, env: dict, monkeypatch) -> None:
        monkeypatch.setattr(ModelEvaluator, "_write_scores", lambda self, *args, **kwargs: Path("/nowhere/x.parquet"))

        experiment(env).run(SCENARIO, seeds=[1])

        assert files(env["config"]) == {f"{NAME.format(seed=1)}_best.pt"}


class TestResumability:
    def test_finished_run_with_a_checkpoint_is_only_evaluated(self, env: dict) -> None:
        config = env["config"]
        experiment(env, evaluate=False).run(SCENARIO, seeds=[1])
        best = config.model_dir / f"{NAME.format(seed=1)}_best.pt"
        digest = sha256_file(best)

        results = experiment(env).run(SCENARIO, seeds=[1])

        assert len(read_registry(config.run_registry_path)) == 1  # not trained again
        (entry,) = read_registry(config.evaluation_registry_path)
        assert entry["evaluated_from"] == "checkpoint" and entry["best_checkpoint_sha256"] == digest
        # the checkpoint reproduces the validation score of the training log
        assert entry["val_pr_auc"] == pytest.approx(entry["val_pr_auc_training"], abs=1e-5)
        assert len(results) == 1 and files(config) == set()

    def test_evaluated_runs_are_skipped(self, env: dict) -> None:
        config = env["config"]
        experiment(env).run(SCENARIO, seeds=[1])

        again = experiment(env).run(SCENARIO, seeds=[1])

        assert again.empty
        assert len(read_registry(config.run_registry_path)) == 1
        assert len(read_registry(config.evaluation_registry_path)) == 1

    def test_rerun_trains_again(self, env: dict) -> None:
        experiment(env).run(SCENARIO, seeds=[1])

        experiment(env, rerun=True).run(SCENARIO, seeds=[1])

        assert len(read_registry(env["config"].run_registry_path)) == 2

    def test_changed_settings_train_again(self, env: dict) -> None:
        experiment(env).run(SCENARIO, seeds=[1])

        experiment(env, training_config=training_config(learning_rate=1e-3)).run(SCENARIO, seeds=[1])

        assert [e["training_config"]["learning_rate"] for e in read_registry(env["config"].run_registry_path)] == [
            5e-3,
            1e-3,
        ]

    def test_smoke_runs_are_flagged_and_never_reused_or_reported(self, env: dict) -> None:
        config = env["config"]
        smoke = training_config(max_train_samples=16, max_val_samples=8, max_test_samples=8)
        experiment(env, training_config=smoke).run(SCENARIO, seeds=[1])
        experiment(env, training_config=smoke).run(SCENARIO, seeds=[1])  # smoke is never skipped

        entries = read_registry(config.evaluation_registry_path)
        assert [entry["smoke"] for entry in entries] == [True, True]
        assert all(0 < entry["n_test"] <= 8 for entry in entries)  # the stratified limit rounds down
        assert ModelEvaluator(config).evaluated_runs() == set()
        with pytest.raises(ValueError, match="No evaluated runs"):
            ResultsReport(config).run(include_baselines=False)

    def test_evaluate_only_never_trains(self, env: dict) -> None:
        results = experiment(env).evaluate_only(SCENARIO, [1])

        assert results.empty and files(env["config"]) == set()
        assert not env["config"].run_registry_path.exists()

    def test_evaluate_only_rejects_a_training_only_experiment(self, env: dict) -> None:
        with pytest.raises(ValueError, match="evaluate=True"):
            experiment(env, evaluate=False).evaluate_only(SCENARIO, [1])


class TestResultsReport:
    @pytest.fixture
    def evaluated(self, env: dict) -> DatasetConfig:
        experiment(env).run(SCENARIO, seeds=[42, 43])
        config = env["config"]
        baseline_dir = (
            config.artifacts_dir / "report" / "defectors" / "baseline" / "TfidfLogRegBaseline" / "20260101_000000"
        )
        baseline_dir.mkdir(parents=True)
        pd.DataFrame(
            {
                "scenario": [SCENARIO.value] * 2, "model": ["tfidf"] * 2, "fold": [0, 0], "seed": [42, 43],
                "pr_auc": [0.5, 0.6], "f1": [0.5, 0.5], "mcc": [0.1, 0.2], "roc_auc": [0.6, 0.7],
                "prevalence_baseline_pr_auc": [0.4, 0.4],
            }
        ).to_csv(baseline_dir / "baseline_results.csv", index=False)  # fmt: skip
        (baseline_dir / f"baseline_{SCENARIO.value}.json").write_text(
            json.dumps({"exclude_repos": None, "equalize_train_size": None})
        )
        return config

    def test_tables_report_and_evidence_are_written(self, evaluated: DatasetConfig) -> None:
        tables = ResultsReport(evaluated).run(bootstrap=5)

        summary = tables["summary"].set_index("model")
        assert summary.loc["codebert", "n_runs"] == 2 and summary.loc["codebert", "unit"] == "seed"
        assert list(tables["baselines"]["model"].unique()) == ["tfidf"]
        assert not tables["per_repo"].empty and {"repo", "pr_auc", "f1"} <= set(tables["per_repo"].columns)
        assert {"pr_auc_ci_low", "pr_auc_ci_high"} <= set(tables["bootstrap_ci"].columns)
        report_dir = next(
            (evaluated.artifacts_dir / "report" / "defectors" / "model_evaluation" / "ModelEvaluation").iterdir()
        )
        assert {"results.md", "summary.csv", "runs.csv", "per_repo.csv", "coverage.csv", "efficiency.csv"} <= {
            path.name for path in report_dir.iterdir()
        }
        markdown = (report_dir / "results.md").read_text(encoding="utf-8")
        assert "## Test results" in markdown and "codebert" in markdown
        assert any(
            line.startswith("| tfidf | Within_Domain_ML_DL") and "0.550" in line for line in markdown.splitlines()
        )

    def test_coverage_lists_the_runs_the_protocol_still_expects(self, evaluated: DatasetConfig) -> None:
        tables = ResultsReport(evaluated).run(include_baselines=False)

        coverage = tables["coverage"].set_index("scenario")
        assert coverage.loc[SCENARIO.value, "evaluated"] == 2 and coverage.loc[SCENARIO.value, "missing"] == 1
        assert coverage.loc[SCENARIO.value, "missing_runs"] == NAME.format(seed=44)
        assert coverage.loc["Group_KFold_Non_ML", "expected"] == 10 and coverage["expected"].sum() == 35
        assert "baselines" not in tables


class TestPruner:
    def test_prune_files_removes_only_existing_files_and_counts_bytes(self, tmp_path: Path) -> None:
        (tmp_path / "a_last.pt").write_bytes(b"x" * 100)
        (tmp_path / "a_last.pt.tmp").write_bytes(b"y" * 10)
        lines: list[str] = []

        report = prune_files(checkpoint_files(tmp_path, "a", ("last", "best")), log=lines.append)

        assert report.bytes_freed == 110 and len(report.removed) == 2
        assert list(tmp_path.iterdir()) == [] and "freed" in lines[0]

    def test_sha256_matches_hashlib(self, tmp_path: Path) -> None:
        data = np.random.default_rng(0).bytes(3 * (1 << 20) + 7)
        (tmp_path / "f.pt").write_bytes(data)
        assert sha256_file(tmp_path / "f.pt") == hashlib.sha256(data).hexdigest()


class TestCommands:
    def test_train_prunes_and_evaluates_by_default(self) -> None:
        args = ParserArgs.build_parser().parse_args(
            ["train", "--dataset", "defectors", "--scenario", "ML_to_NonML", "--model", "codet5"]
        )
        assert not (args.no_evaluate or args.keep_last or args.keep_best or args.rerun)

    def test_train_flags_parse(self) -> None:
        args = ParserArgs.build_parser().parse_args(
            ["train", "--dataset", "d", "--scenario", "ML_to_NonML", "--model", "codebert", "--no-evaluate",
             "--keep-last", "--keep-best", "--rerun", "--max-test-samples", "8"]
        )  # fmt: skip
        assert args.no_evaluate and args.keep_last and args.keep_best and args.rerun and args.max_test_samples == 8

    def test_evaluate_and_report_commands_parse(self) -> None:
        parser = ParserArgs.build_parser()
        evaluate = parser.parse_args(["evaluate", "--dataset", "defectors", "--model", "codebert", "--seeds", "42,43"])
        report = parser.parse_args(["report-results", "--dataset", "defectors", "--bootstrap", "200"])
        assert (evaluate.command, evaluate.scenario, evaluate.seeds) == ("evaluate", None, "42,43")
        assert (report.command, report.bootstrap, report.no_baselines) == ("report-results", 200, False)


class TestEvaluateCommand:
    def test_evaluate_command_scores_earlier_runs_and_prunes_them(self, env: dict, monkeypatch) -> None:
        from argparse import Namespace

        from software_defects.cli.runner import RunnerCLI
        from software_defects.models.experiments import training_experiment

        config = env["config"]
        experiment(env, evaluate=False).run(SCENARIO, seeds=[42, 43])
        assert len(files(config)) == 2  # two best.pt, no last.pt
        monkeypatch.setitem(training_experiment.TRAINABLE_MODELS, "codebert", (build_codebert, "tiny-codebert"))
        arguments = Namespace(
            dataset="defectors", model=None, scenario=None, fold=None, seeds=None, input_dir=None,
            checkpoint_dir=None, keep_last=False, keep_best=False,
        )  # fmt: skip

        assert RunnerCLI.run_evaluate(config.project_root, arguments) == 0

        entries = read_registry(config.evaluation_registry_path)
        assert sorted(entry["seed"] for entry in entries) == [42, 43]
        assert {entry["evaluated_from"] for entry in entries} == {"checkpoint"} and files(config) == set()
        assert len(read_registry(config.run_registry_path)) == 2  # nothing was trained again

        with pytest.raises(ValueError, match="No finished training runs"):
            RunnerCLI.run_evaluate(config.project_root, Namespace(**{**vars(arguments), "model": "codet5"}))
