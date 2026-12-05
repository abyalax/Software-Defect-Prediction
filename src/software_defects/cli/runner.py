"""Runner CLI for the research project"""

from __future__ import annotations

import argparse
from pathlib import Path


class RunnerCLI:
    """Runner for CLI commands."""

    @staticmethod
    def run_inspect_data(project_root: Path, dataset: str, nrows: int | None, checkpoints: str | None) -> int:
        """Execute dataset exploratory with specified checkpoints."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.dataset_explorer import DefectorsDatasetExplorer

        dataset_config = DatasetConfig(
            project_root=project_root,
            dataset_name=dataset,
            row_limit=nrows,
        )

        # Parse checkpoints argument
        checkpoint_list = None
        if checkpoints is not None:
            checkpoint_list = []
            for part in checkpoints.split(","):
                part = part.strip()
                if "-" in part:
                    # Handle range like "5-7"
                    start, end = map(int, part.split("-"))
                    checkpoint_list.extend(range(start, end + 1))
                else:
                    checkpoint_list.append(int(part))

        # Use the dataset explorer with specified checkpoints
        explorer = DefectorsDatasetExplorer(config=dataset_config, checkpoints=checkpoint_list)
        explorer.run()
        return 0

    @staticmethod
    def run_pipeline(
        project_root: Path,
        dataset: str,
        scenario: str,
        output_dir: Path | None,
        commit_level: bool,
        tokenize: bool,
        fold: int | None = None,
    ) -> int:
        """Execute the data processing pipeline."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.pipeline import DefectorsDataPipeline
        from software_defects.data.defectors.split_generator import (
            GROUP_KFOLD_N_FOLDS,
            GROUP_KFOLD_SCENARIOS,
            SplitScenario,
        )

        dataset_config = DatasetConfig(
            project_root=project_root,
            dataset_name=dataset,
        )

        # Use default output_dir if not provided
        if output_dir is None:
            output_dir = dataset_config.processed_dir

        # Convert scenario string to enum (handle underscore conversion)
        scenario_map = {
            "ML_to_NonML": SplitScenario.ML_TO_NON_ML,
            "NonML_to_ML": SplitScenario.NON_ML_TO_ML,
            "Repository_Level_Split": SplitScenario.REPO_LEVEL_SPLIT,
            "Within_Domain_ML_DL": SplitScenario.WITHIN_DOMAIN_ML_DL,
            "Within_Domain_Non_ML": SplitScenario.WITHIN_DOMAIN_NON_ML,
            "Group_KFold_ML_DL": SplitScenario.GROUP_KFOLD_ML_DL,
            "Group_KFold_Non_ML": SplitScenario.GROUP_KFOLD_NON_ML,
        }
        scenario_enum = scenario_map.get(scenario)
        if scenario_enum is None:
            raise ValueError(f"Unknown scenario: {scenario}")

        # Group K-Fold writes one processed directory per fold; other scenarios have a single split
        if scenario_enum in GROUP_KFOLD_SCENARIOS:
            folds = [fold] if fold is not None else list(range(GROUP_KFOLD_N_FOLDS))
        elif fold is not None:
            raise ValueError("--fold is only valid for the Group_KFold scenarios")
        else:
            folds = [0]

        for fold_index in folds:
            # A fresh pipeline per fold keeps each fold's report separate
            pipeline = DefectorsDataPipeline(config=dataset_config)
            pipeline.run_pipeline(
                scenario=scenario_enum,
                output_dir=output_dir,
                commit_level=commit_level,
                tokenize=tokenize,
                fold=fold_index,
            )
        return 0

    @staticmethod
    def run_baseline(
        project_root: Path,
        dataset: str,
        scenario: str,
        input_dir: Path | None,
        seeds: list[int],
        equalize_train_size: int | None,
        model: str = "tfidf",
        exclude_repos: str | None = None,
        fold: int | None = None,
    ) -> int:
        """Execute a baseline (TF-IDF + Logistic Regression, or diff-size features only)."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import SplitScenario
        from software_defects.models.baselines.baseline_experiment import BaselineExperiment

        dataset_config = DatasetConfig(
            project_root=project_root,
            dataset_name=dataset,
        )

        # Use default input_dir if not provided
        if input_dir is None:
            input_dir = dataset_config.processed_dir

        # Parse exclude_repos if provided
        exclude_repos_list = None
        if exclude_repos is not None:
            exclude_repos_list = [repo.strip() for repo in exclude_repos.split(",")]

        experiment = BaselineExperiment(config=dataset_config, input_dir=input_dir, model_name=model)
        experiment.run(
            scenario=SplitScenario(scenario),
            seeds=seeds,
            equalize_train_size=equalize_train_size,
            exclude_repos=exclude_repos_list,
            fold=fold,
        )
        return 0

    @staticmethod
    def run_verify_tokenization(
        project_root: Path,
        dataset: str,
        scenario: str,
        input_dir: Path | None,
        fold: int | None = None,
    ) -> int:
        """Verify the tokenized model inputs of one scenario; returns 1 when a check fails."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import SplitScenario
        from software_defects.data.defectors.tokenization_verifier import CHECK_COLUMNS, TokenizationVerifier

        dataset_config = DatasetConfig(
            project_root=project_root,
            dataset_name=dataset,
        )

        if input_dir is None:
            input_dir = dataset_config.processed_dir

        report = TokenizationVerifier(config=dataset_config, input_dir=input_dir).run(
            scenario=SplitScenario(scenario),
            fold=fold,
        )
        return 1 if int(report[CHECK_COLUMNS].sum().sum()) else 0

    @staticmethod
    def run_build_split_manifest(
        project_root: Path,
        dataset: str,
        scenario: str | None,
        fold: int | None,
        manifest_dir: Path | None,
    ) -> int:
        """Save the row-level split manifest (ids and hashes) of one or all scenarios."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_manifest import DefectorsSplitManifest

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=dataset)
        manifest = DefectorsSplitManifest(config=dataset_config, manifest_dir=manifest_dir)
        manifest.build(scenarios=RunnerCLI._manifest_scenarios(scenario), fold=fold)
        return 0

    @staticmethod
    def run_verify_split_manifest(
        project_root: Path,
        dataset: str,
        scenario: str | None,
        fold: int | None,
        manifest_dir: Path | None,
    ) -> int:
        """Verify the stored split manifests against a fresh split; returns 1 when a check fails."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_manifest import DefectorsSplitManifest

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=dataset)
        manifest = DefectorsSplitManifest(config=dataset_config, manifest_dir=manifest_dir)
        ok = manifest.verify(scenarios=RunnerCLI._manifest_scenarios(scenario), fold=fold)
        return 0 if ok else 1

    @staticmethod
    def run_train(project_root: Path, arguments: argparse.Namespace) -> int:
        """Fine-tune a Transformer classifier on the train/val split of one scenario."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import SplitScenario
        from software_defects.models.experiments.training_experiment import TRAINABLE_MODELS, TrainingExperiment
        from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

        dataset_config = DatasetConfig(
            project_root=project_root,
            dataset_name=arguments.dataset,
            tokenizer_max_length=arguments.max_length,
        )
        training_config = TrainingConfig(
            learning_rate=arguments.learning_rate,
            weight_decay=arguments.weight_decay,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            gradient_accumulation_steps=arguments.grad_accum,
            eval_batch_size=arguments.eval_batch_size,
            warmup_ratio=arguments.warmup_ratio,
            max_length=arguments.max_length,
            length_bucketing=not arguments.no_length_bucketing,
            class_weight=arguments.class_weight,
            precision=arguments.precision,
            max_train_samples=arguments.max_train_samples,
            max_val_samples=arguments.max_val_samples,
            max_test_samples=arguments.max_test_samples,
            checkpoint_every_updates=arguments.checkpoint_every,
        )
        classifier_config = ClassifierConfig(
            pretrained_name=TRAINABLE_MODELS[arguments.model][1],
            gradient_checkpointing=arguments.gradient_checkpointing,
            cache_dir=str(dataset_config.model_cache_dir),
        )
        seeds = [int(seed) for seed in arguments.seeds.split(",")] if arguments.seeds else None

        experiment = TrainingExperiment(
            config=dataset_config,
            model_key=arguments.model,
            input_dir=arguments.input_dir or dataset_config.processed_dir,
            training_config=training_config,
            classifier_config=classifier_config,
            checkpoint_dir=arguments.checkpoint_dir,
            evaluate=not arguments.no_evaluate,
            prune_last=not arguments.keep_last,
            prune_best=not arguments.keep_best,
            rerun=arguments.rerun,
            # last.pt files from before checkpoints carried a signature are earlier `train` runs: keep resuming
            accept_unsigned_resume=True,
        )
        experiment.run(
            scenario=SplitScenario(arguments.scenario),
            seeds=seeds,
            fold=arguments.fold,
            resume=arguments.resume,
        )
        return 0

    @staticmethod
    def run_evaluate(project_root: Path, arguments: argparse.Namespace) -> int:
        """Evaluate runs that were trained earlier and still have a best checkpoint, then prune them."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import GROUP_KFOLD_SCENARIOS, SplitScenario
        from software_defects.models.evaluation.run_registry import is_smoke_entry, latest_by_run, read_registry
        from software_defects.models.experiments.training_experiment import TRAINABLE_MODELS, TrainingExperiment
        from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        checkpoint_dir = arguments.checkpoint_dir or dataset_config.model_dir
        seeds = {int(seed) for seed in arguments.seeds.split(",")} if arguments.seeds else None

        entries = [
            entry
            for entry in latest_by_run(
                [e for e in read_registry(dataset_config.run_registry_path) if not is_smoke_entry(e)]
            ).values()
            if (arguments.model is None or entry["model"] == arguments.model)
            and (arguments.scenario is None or entry["scenario"] == arguments.scenario)
            and (arguments.fold is None or int(entry["fold"]) == arguments.fold)
            and (seeds is None or int(entry["seed"]) in seeds)
        ]
        if not entries:
            raise ValueError("No finished training runs in the registry match the filters.")

        # One experiment per (model, scenario), configured with the settings recorded for its runs
        groups: dict[tuple[str, str], list[dict]] = {}
        for entry in entries:
            groups.setdefault((entry["model"], entry["scenario"]), []).append(entry)
        for (model, scenario), group in sorted(groups.items()):
            recorded = group[0]["training_config"]
            training_config = TrainingConfig(
                **{key: recorded[key] for key in TrainingConfig.__dataclass_fields__ if key in recorded}
            )
            classifier = group[0].get("classifier_config", {})
            classifier_config = ClassifierConfig(
                pretrained_name=TRAINABLE_MODELS[model][1],
                gradient_checkpointing=classifier.get("gradient_checkpointing", False),
                cache_dir=str(dataset_config.model_cache_dir),
            )
            experiment = TrainingExperiment(
                config=DatasetConfig(
                    project_root=project_root,
                    dataset_name=arguments.dataset,
                    tokenizer_max_length=training_config.max_length,
                ),
                model_key=model,
                input_dir=arguments.input_dir or dataset_config.processed_dir,
                training_config=training_config,
                classifier_config=classifier_config,
                checkpoint_dir=checkpoint_dir,
                evaluate=True,
                prune_last=not arguments.keep_last,
                prune_best=not arguments.keep_best,
            )
            folds = sorted({int(entry["fold"]) for entry in group})
            for fold in folds:
                fold_seeds = sorted(int(entry["seed"]) for entry in group if int(entry["fold"]) == fold)
                by_fold = SplitScenario(scenario) in GROUP_KFOLD_SCENARIOS
                experiment.evaluate_only(SplitScenario(scenario), fold_seeds, fold if by_fold else None)
        return 0

    @staticmethod
    def run_report_results(project_root: Path, arguments: argparse.Namespace) -> int:
        """Aggregate the evaluated runs into the final tables and the Markdown report."""
        from software_defects.config import DatasetConfig
        from software_defects.models.evaluation.results_report import ResultsReport

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        ResultsReport(dataset_config).run(
            models=[arguments.model] if arguments.model else None,
            scenarios=[arguments.scenario] if arguments.scenario else None,
            bootstrap=arguments.bootstrap,
            include_baselines=not arguments.no_baselines,
        )
        return 0

    @staticmethod
    def run_benchmark_model(project_root: Path, arguments: argparse.Namespace) -> int:
        """Benchmark one Transformer classifier at full length and print the run-time estimate."""
        from software_defects.config import DatasetConfig
        from software_defects.models.experiments.model_benchmark import ModelBenchmark
        from software_defects.models.experiments.training_experiment import TRAINABLE_MODELS
        from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        benchmark = ModelBenchmark(
            dataset_config,
            arguments.model,
            training_config=TrainingConfig(precision=arguments.precision, max_length=arguments.seq_len),
            classifier_config=ClassifierConfig(
                pretrained_name=TRAINABLE_MODELS[arguments.model][1],
                gradient_checkpointing=arguments.gradient_checkpointing,
                cache_dir=str(dataset_config.model_cache_dir),
            ),
        )
        batch_sizes = [int(size) for size in arguments.batch_sizes.split(",")]
        benchmark.run(batch_sizes, arguments.seq_len, arguments.steps, arguments.epochs)
        return 0

    @staticmethod
    def _models_from(value: str) -> list[str]:
        """Expand ``all`` into both models."""
        return ["codebert", "codet5"] if value == "all" else [value]

    @staticmethod
    def run_tune(project_root: Path, arguments: argparse.Namespace) -> int:
        """Tune the hyperparameters of one or both models per scenario and freeze the winners."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import SplitScenario
        from software_defects.models.experiments.training_experiment import TRAINABLE_MODELS
        from software_defects.models.finetune_campaign import MAIN_SCENARIOS
        from software_defects.models.hyperparameter_tuning import HyperparameterTuner
        from software_defects.models.training.classifier_config import ClassifierConfig, TrainingConfig

        dataset_config = DatasetConfig(
            project_root=project_root, dataset_name=arguments.dataset, tokenizer_max_length=arguments.max_length
        )
        base_training = TrainingConfig(
            learning_rate=arguments.learning_rate,
            weight_decay=arguments.weight_decay,
            epochs=arguments.epochs,
            batch_size=arguments.batch_size,
            gradient_accumulation_steps=arguments.grad_accum,
            warmup_ratio=arguments.warmup_ratio,
            max_length=arguments.max_length,
            length_bucketing=not arguments.no_length_bucketing,
            class_weight=arguments.class_weight,
            precision=arguments.precision,
            eval_batch_size=arguments.eval_batch_size,
            checkpoint_every_updates=arguments.checkpoint_every,
            early_stopping_patience=arguments.patience,
        )
        scenarios = [SplitScenario(arguments.scenario)] if arguments.scenario else MAIN_SCENARIOS
        for model in RunnerCLI._models_from(arguments.model):
            tuner = HyperparameterTuner(
                dataset_config,
                model,
                arguments.input_dir or dataset_config.processed_dir,
                base_training=base_training,
                classifier_config=ClassifierConfig(
                    pretrained_name=TRAINABLE_MODELS[model][1],
                    gradient_checkpointing=arguments.gradient_checkpointing,
                    cache_dir=str(dataset_config.model_cache_dir),
                ),
                n_trials=arguments.n_trials,
                search_seed=arguments.search_seed,
                tune_seed=arguments.tune_seed,
                tune_train_samples=arguments.tune_train_samples or None,
                tune_val_samples=arguments.tune_val_samples or None,
                keep_trial_checkpoints=arguments.keep_trial_checkpoints,
            )
            if arguments.dry_run:
                plan = tuner.plan(scenarios)
                print(plan.to_string(index=False))
                hours = plan["hours_max"].sum() if plan["hours_max"].notna().any() else None
                bound = "n/a (run benchmark-model first)" if hours is None else f"{hours:.1f} h"
                print(f"\n{model}: {len(plan)} trials, upper bound {bound}")
                continue
            for scenario in scenarios:
                tuner.run(scenario, force=arguments.force)
        return 0

    @staticmethod
    def run_finetune_all(project_root: Path, arguments: argparse.Namespace) -> int:
        """Run (or resume) the final fine-tuning campaign, or print its progress with ``--dry-run``."""
        from software_defects.config import DatasetConfig
        from software_defects.data.defectors.split_generator import SplitScenario
        from software_defects.models.finetune_campaign import FineTuningCampaign

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        campaign = FineTuningCampaign(
            dataset_config,
            arguments.input_dir or dataset_config.processed_dir,
            models=RunnerCLI._models_from(arguments.model),
            scenarios=[SplitScenario(arguments.scenario)] if arguments.scenario else None,
            fold=arguments.fold,
            seeds=[int(seed) for seed in arguments.seeds.split(",")] if arguments.seeds else None,
            checkpoint_dir=arguments.checkpoint_dir,
            keep_last=arguments.keep_last,
        )
        if not arguments.dry_run:
            campaign.run(max_hours=arguments.max_hours)
        status = campaign.status()
        print(status.to_string(index=False))
        print(f"\npending runs: {int(status['pending'].sum())} of {int(status['planned'].sum())}")
        return 0

    @staticmethod
    def run_audit_protocol(project_root: Path, arguments: argparse.Namespace) -> int:
        """Audit the tuning protocol; returns 1 when a rule is violated."""
        from software_defects.config import DatasetConfig
        from software_defects.models.protocol_audit import OK, VIOLATION, ProtocolAudit

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        audit = ProtocolAudit(dataset_config)
        findings = audit.run()
        report = audit.save(findings)
        for finding in findings:
            if finding.severity != OK:
                print(f"[{finding.severity.upper()}] {finding.rule} {finding.subject}: {finding.message}")
        print(
            f"{sum(f.severity == OK for f in findings)} ok, {report['n_warnings']} warnings, "
            f"{report['n_violations']} violations -> {dataset_config.protocol_audit_path}"
        )
        return 1 if any(f.severity == VIOLATION for f in findings) else 0

    @staticmethod
    def run_learning_curves(project_root: Path, arguments: argparse.Namespace) -> int:
        """Plot learning curves of one stage and print the runs flagged as overfitting."""
        from software_defects.config import DatasetConfig
        from software_defects.reporting.learning_curves import write_learning_curves

        dataset_config = DatasetConfig(project_root=project_root, dataset_name=arguments.dataset)
        summary = write_learning_curves(
            dataset_config,
            arguments.stage,
            models=RunnerCLI._models_from(arguments.model) if arguments.model != "all" else None,
            scenarios=[arguments.scenario] if arguments.scenario else None,
        )
        if summary.empty:
            print(f"No {arguments.stage} runs found in the registry.")
            return 0
        print(summary["status"].value_counts().to_string())
        flagged = summary[summary["status"] == "overfit"]
        if len(flagged):
            print("\nOverfit (validation loss rises while train loss falls):")
            print(flagged[["model", "scenario", "run", "best_epoch", "val_loss_rise"]].to_string(index=False))
        print(f"\nFigures and summary in {dataset_config.curves_dir}")
        return 0

    @staticmethod
    def _manifest_scenarios(scenario: str | None) -> list | None:
        """Convert the optional --scenario value into the list the manifest class expects."""
        from software_defects.data.defectors.split_generator import SplitScenario

        return [SplitScenario(scenario)] if scenario is not None else None
