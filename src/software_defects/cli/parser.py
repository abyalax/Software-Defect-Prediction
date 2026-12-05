"""Parser for the LSTM Autoencoder research project CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

MANIFEST_SCENARIO_CHOICES = [
    "ML_to_NonML",
    "NonML_to_ML",
    "Repository_Level_Split",
    "Within_Domain_ML_DL",
    "Within_Domain_Non_ML",
    "Group_KFold_ML_DL",
    "Group_KFold_Non_ML",
]


class ParserArgs:
    """Parser for CLI arguments."""

    @staticmethod
    def _add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--project-root",
            type=Path,
            default=Path.cwd(),
            help="Project root containing data/raw/.",
        )
        parser.add_argument(
            "--dataset",
            type=str,
            required=True,
            help="Dataset folder name in data/raw/ (e.g., financial_fraud_detection).",
        )
        parser.add_argument(
            "--nrows",
            type=int,
            default=None,
            help="Read only the first N rows (quick trial run).",
        )
        parser.add_argument(
            "--checkpoints",
            type=str,
            default=None,
            help="Comma-separated list of checkpoint numbers to run (e.g., '1,3,5-7'). Runs all if not specified.",
        )

    @staticmethod
    def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
        ParserArgs._add_dataset_arguments(parser)
        parser.add_argument(
            "--scenario",
            type=str,
            default="Repository_Level_Split",
            choices=[
                "ML_to_NonML",
                "NonML_to_ML",
                "Repository_Level_Split",
                "Within_Domain_ML_DL",
                "Within_Domain_Non_ML",
                "Group_KFold_ML_DL",
                "Group_KFold_Non_ML",
            ],
            help="Split scenario to use (default: Repository_Level_Split).",
        )
        parser.add_argument(
            "--output-dir",
            type=Path,
            default=None,
            help="Directory to save processed data (default: data/processed/split/defectors).",
        )
        parser.add_argument(
            "--commit-level",
            action="store_true",
            help="Aggregate data to commit-level instead of file-level.",
        )
        parser.add_argument(
            "--no-tokenize",
            action="store_true",
            help="Skip tokenization step.",
        )
        parser.add_argument(
            "--fold",
            type=int,
            default=None,
            choices=range(5),
            help="Fold index (0-4) for the Group_KFold scenarios. Runs all 5 folds if not specified.",
        )

    @staticmethod
    def _add_manifest_arguments(parser: argparse.ArgumentParser) -> None:
        # No --nrows: a manifest only makes sense for the full dataset
        parser.add_argument(
            "--project-root",
            type=Path,
            default=Path.cwd(),
            help="Project root containing data/raw/ and artifacts/.",
        )
        parser.add_argument(
            "--dataset",
            type=str,
            required=True,
            help="Dataset folder name in data/raw/ (e.g., defectors).",
        )
        parser.add_argument(
            "--scenario",
            type=str,
            default=None,
            choices=MANIFEST_SCENARIO_CHOICES,
            help="Split scenario (default: all seven scenarios).",
        )
        parser.add_argument(
            "--fold",
            type=int,
            default=None,
            choices=range(5),
            help="Fold index (0-4), only together with a Group_KFold scenario. All 5 folds if not specified.",
        )
        parser.add_argument(
            "--manifest-dir",
            type=Path,
            default=None,
            help="Directory of the manifests (default: artifacts/split_manifest/<dataset>).",
        )

    @staticmethod
    def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
        # No --nrows/--checkpoints: training reads the tokenized parquet files written by run-pipeline
        parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Project root containing data/.")
        parser.add_argument("--dataset", type=str, required=True, help="Dataset folder name (e.g., defectors).")
        parser.add_argument("--scenario", type=str, required=True, choices=MANIFEST_SCENARIO_CHOICES)
        parser.add_argument("--model", type=str, required=True, choices=["codebert", "codet5"])
        parser.add_argument(
            "--input-dir",
            type=Path,
            default=None,
            help="Directory with the pipeline output (default: data/processed/split/<dataset>).",
        )
        parser.add_argument(
            "--checkpoint-dir",
            type=Path,
            default=None,
            help="Directory for checkpoints (default: artifacts/model/<dataset>).",
        )
        parser.add_argument(
            "--seeds",
            type=str,
            default=None,
            help="Comma-separated seeds. Default: 42,43,44 (non-fold scenarios) or 42,43 per fold (Group K-Fold).",
        )
        parser.add_argument(
            "--fold",
            type=int,
            default=None,
            choices=range(5),
            help="Fold index (0-4) for the Group_KFold scenarios. Trains all 5 folds if not specified.",
        )
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--batch-size", type=int, default=8, help="Samples per micro-batch.")
        parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
        parser.add_argument(
            "--eval-batch-size",
            type=int,
            default=32,
            help=(
                "Samples per validation/test batch (no gradients)Lower it (8-16) to save VRAM; scores are unchanged."
            ),
        )
        parser.add_argument("--learning-rate", type=float, default=2e-5)
        parser.add_argument("--weight-decay", type=float, default=0.01)
        parser.add_argument("--warmup-ratio", type=float, default=0.1)
        parser.add_argument("--max-length", type=int, default=512)
        parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        parser.add_argument("--class-weight", type=str, default="balanced", choices=["none", "balanced"])
        parser.add_argument(
            "--gradient-checkpointing", action="store_true", help="Trade compute for VRAM (needed for 6 GB GPUs)."
        )
        parser.add_argument(
            "--no-length-bucketing", action="store_true", help="Pad to the longest sample of a random batch."
        )
        parser.add_argument("--resume", action="store_true", help="Continue runs from their last checkpoint.")
        parser.add_argument(
            "--checkpoint-every",
            type=int,
            default=200,
            help="Also save last.pt every N optimizer updates inside an epoch (0 = only at epoch end). "
            "Each save writes the full model and optimizer state (about 1.5 GB for CodeBERT).",
        )
        parser.add_argument(
            "--max-train-samples", type=int, default=None, help="Smoke test: use only the first N training rows."
        )
        parser.add_argument(
            "--max-val-samples", type=int, default=None, help="Smoke test: use only the first N validation rows."
        )
        parser.add_argument(
            "--max-test-samples", type=int, default=None, help="Smoke test: use only the first N test rows."
        )
        parser.add_argument(
            "--no-evaluate",
            action="store_true",
            help="Train only (tuning runs on validation). Default: evaluate every run on the test split right "
            "after training and save its scores and metrics.",
        )
        parser.add_argument(
            "--keep-last",
            action="store_true",
            help="Keep last.pt (resume state). Default: delete it as soon as the run is recorded.",
        )
        parser.add_argument(
            "--keep-best",
            action="store_true",
            help="Keep best.pt after the evaluation. Default: delete it once scores, metrics and the checkpoint "
            "hash are saved (ignored with --no-evaluate, which always keeps it).",
        )
        parser.add_argument(
            "--rerun",
            action="store_true",
            help="Train runs again even when they are already finished (default: skip them, or only evaluate "
            "when their best.pt is still on disk).",
        )

    @staticmethod
    def _add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="Project root containing data/.")
        parser.add_argument("--dataset", type=str, required=True, help="Dataset folder name (e.g., defectors).")
        parser.add_argument("--model", type=str, default=None, choices=["codebert", "codet5"], help="Default: both.")
        parser.add_argument(
            "--scenario", type=str, default=None, choices=MANIFEST_SCENARIO_CHOICES, help="Default: all scenarios."
        )
        parser.add_argument("--fold", type=int, default=None, choices=range(5), help="Group K-Fold fold; default all.")
        parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds; default: all registered.")
        parser.add_argument("--input-dir", type=Path, default=None, help="Default: data/processed/split/<dataset>.")
        parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Default: artifacts/model/<dataset>.")
        parser.add_argument("--keep-last", action="store_true", help="Keep last.pt of the evaluated runs.")
        parser.add_argument("--keep-best", action="store_true", help="Keep best.pt after its evaluation.")

    @staticmethod
    def _add_tuning_commands(subparsers: argparse._SubParsersAction) -> None:
        """Commands of P3.11 and P4: tune, finetune-all, audit-protocol, learning-curves."""
        model_choices = ["codebert", "codet5", "all"]
        common = argparse.ArgumentParser(add_help=False)
        common.add_argument("--project-root", type=Path, default=Path.cwd(), help="Project root containing data/.")
        common.add_argument("--dataset", type=str, required=True, help="Dataset folder name (e.g., defectors).")

        tune = subparsers.add_parser(
            "tune",
            parents=[common],
            help="Tune hyperparameters per scenario on train/val only, then freeze the winner (P4.2 to P4.5).",
        )
        tune.add_argument("--model", type=str, default="all", choices=model_choices)
        tune.add_argument("--scenario", type=str, default=None, choices=MANIFEST_SCENARIO_CHOICES)
        tune.add_argument("--input-dir", type=Path, default=None)
        tune.add_argument(
            "--n-trials", type=int, default=5, help="Trials per scenario, default configuration included."
        )
        tune.add_argument("--search-seed", type=int, default=2026, help="Seed of the random draw of the candidates.")
        tune.add_argument("--tune-seed", type=int, default=42, help="Training seed of every trial.")
        tune.add_argument("--tune-train-samples", type=int, default=15000, help="Train subsample per trial (0 = all).")
        tune.add_argument(
            "--tune-val-samples", type=int, default=8000, help="Validation subsample per trial (0 = all)."
        )
        tune.add_argument("--force", action="store_true", help="Tune again although a frozen configuration exists.")
        tune.add_argument("--keep-trial-checkpoints", action="store_true")
        tune.add_argument("--dry-run", action="store_true", help="Print the trials and the hour estimate only.")
        # The default configuration (trial t00) and the settings shared by every trial. Use the same micro-batch size,
        # precision and gradient checkpointing as in earlier ``train`` runs.
        tune.add_argument("--batch-size", type=int, default=8, help="Samples per micro-batch (hardware-driven).")
        tune.add_argument("--grad-accum", type=int, default=4, help="Accumulation steps of the default configuration.")
        tune.add_argument(
            "--eval-batch-size",
            type=int,
            default=32,
            help="Samples per validation batch (no gradients). Lower it (8-16) to save VRAM; scores are unchanged.",
        )
        tune.add_argument("--learning-rate", type=float, default=2e-5, help="Default learning rate (trial t00).")
        tune.add_argument("--weight-decay", type=float, default=0.01)
        tune.add_argument("--warmup-ratio", type=float, default=0.1)
        tune.add_argument("--epochs", type=int, default=3, help="Default (maximum) number of epochs.")
        tune.add_argument("--patience", type=int, default=2, help="Early-stopping patience on validation PR-AUC.")
        tune.add_argument("--max-length", type=int, default=512)
        tune.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        tune.add_argument("--class-weight", type=str, default="balanced", choices=["none", "balanced"])
        tune.add_argument("--gradient-checkpointing", action="store_true", help="Needed for 6 GB GPUs.")
        tune.add_argument("--no-length-bucketing", action="store_true")
        tune.add_argument("--checkpoint-every", type=int, default=200, help="Mid-epoch checkpoint cadence (0 = off).")

        finetune = subparsers.add_parser(
            "finetune-all",
            parents=[common],
            help="Run the 70 final runs with the frozen configurations: train, evaluate, prune; resumable (P3.11).",
        )
        finetune.add_argument("--model", type=str, default="all", choices=model_choices)
        finetune.add_argument("--scenario", type=str, default=None, choices=MANIFEST_SCENARIO_CHOICES)
        finetune.add_argument("--fold", type=int, default=None, choices=range(5))
        finetune.add_argument("--seeds", type=str, default=None, help="Override the protocol seeds, e.g. '42,43'.")
        finetune.add_argument("--input-dir", type=Path, default=None)
        finetune.add_argument("--checkpoint-dir", type=Path, default=None)
        finetune.add_argument(
            "--max-hours", type=float, default=None, help="Do not start a group that would pass this."
        )
        finetune.add_argument(
            "--keep-last", action="store_true", help="Keep *_last.pt of finished runs (about 1.5 GB)."
        )
        finetune.add_argument("--dry-run", action="store_true", help="Print the progress table only.")

        subparsers.add_parser(
            "audit-protocol",
            parents=[common],
            help="Check that hyperparameters were frozen before the final results (P4.6); exit 1 on a violation.",
        )

        curves = subparsers.add_parser(
            "learning-curves",
            parents=[common],
            help="Plot train/val loss and val PR-AUC per run and flag overfitting (P4.4).",
        )
        curves.add_argument("--stage", type=str, default="final", choices=["final", "tuning"])
        curves.add_argument("--model", type=str, default="all", choices=model_choices)
        curves.add_argument("--scenario", type=str, default=None, choices=MANIFEST_SCENARIO_CHOICES)

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Build the command-line argument parser."""
        parser = argparse.ArgumentParser(
            prog="lstm-autoencoder",
            description="Research tools for LSTM Autoencoder.",
        )
        subparsers = parser.add_subparsers(
            dest="command",
            required=True,
        )

        inspect_parser = subparsers.add_parser(
            "inspect-data",
            help="Explore and summarize the input dataset.",
        )
        ParserArgs._add_dataset_arguments(inspect_parser)

        pipeline_parser = subparsers.add_parser(
            "run-pipeline",
            help="Run the data processing pipeline.",
        )
        ParserArgs._add_pipeline_arguments(pipeline_parser)

        baseline_parser = subparsers.add_parser(
            "run-baseline",
            help="Run the TF-IDF + Logistic Regression baseline.",
        )
        ParserArgs._add_dataset_arguments(baseline_parser)
        baseline_parser.add_argument(
            "--scenario",
            type=str,
            required=True,
            choices=[
                "ML_to_NonML",
                "NonML_to_ML",
                "Repository_Level_Split",
                "Within_Domain_ML_DL",
                "Within_Domain_Non_ML",
                "Group_KFold_ML_DL",
                "Group_KFold_Non_ML",
                "Cross_Domain_Default",
            ],
            help="Split scenario to evaluate.",
        )
        baseline_parser.add_argument(
            "--input-dir",
            type=Path,
            default=None,
            help="Processed parquet files from the pipeline (default: data/processed/split/defectors).",
        )
        baseline_parser.add_argument(
            "--seeds",
            type=str,
            default="42",
            help="Comma-separated random seeds, e.g. '42,43,44,45,46'.",
        )
        baseline_parser.add_argument(
            "--model",
            type=str,
            default="tfidf",
            choices=["tfidf", "length"],
            help="Baseline model: TF-IDF + Logistic Regression (tfidf) or diff-size features only (length).",
        )
        baseline_parser.add_argument(
            "--equalize-train-size",
            type=int,
            default=None,
            help="Subsample the training set to this many rows.",
        )
        baseline_parser.add_argument(
            "--exclude-repos",
            type=str,
            default=None,
            help="Comma-separated list of repositories to exclude from the analysis (e.g., 'openpilot').",
        )
        baseline_parser.add_argument(
            "--fold",
            type=int,
            default=None,
            choices=range(5),
            help="Fold index (0-4) for the Group_KFold scenarios. Runs all 5 folds if not specified.",
        )

        verify_parser = subparsers.add_parser(
            "verify-tokenization",
            help="Verify the tokenized model inputs of a scenario (truncation share, special tokens, intact path).",
        )
        ParserArgs._add_dataset_arguments(verify_parser)
        verify_parser.add_argument(
            "--scenario",
            type=str,
            required=True,
            choices=[
                "ML_to_NonML",
                "NonML_to_ML",
                "Repository_Level_Split",
                "Within_Domain_ML_DL",
                "Within_Domain_Non_ML",
                "Group_KFold_ML_DL",
                "Group_KFold_Non_ML",
            ],
            help="Split scenario to verify.",
        )
        verify_parser.add_argument(
            "--input-dir",
            type=Path,
            default=None,
            help="Processed parquet files from the pipeline (default: data/processed/split/defectors).",
        )
        verify_parser.add_argument(
            "--fold",
            type=int,
            default=None,
            choices=range(5),
            help="Fold index (0-4) for the Group_KFold scenarios. Verifies all 5 folds if not specified.",
        )

        build_manifest_parser = subparsers.add_parser(
            "build-split-manifest",
            help="Save the row ids of train/val/test per scenario and fold, with their SHA-256 hashes.",
        )
        ParserArgs._add_manifest_arguments(build_manifest_parser)

        verify_manifest_parser = subparsers.add_parser(
            "verify-split-manifest",
            help="Check the stored split manifests against a fresh regeneration from the raw data.",
        )
        ParserArgs._add_manifest_arguments(verify_manifest_parser)

        train_parser = subparsers.add_parser(
            "train",
            help="Fine-tune CodeBERT or CodeT5-small on a split scenario (train/val only, test stays untouched).",
        )
        ParserArgs._add_train_arguments(train_parser)

        evaluate_parser = subparsers.add_parser(
            "evaluate",
            help="Evaluate trained runs that still have a best.pt (test metrics, scores, hash), then delete it.",
        )
        ParserArgs._add_evaluate_arguments(evaluate_parser)

        results_parser = subparsers.add_parser(
            "report-results",
            help="Aggregate all evaluated runs into the final tables, per-repository metrics and results.md.",
        )
        results_parser.add_argument("--project-root", type=Path, default=Path.cwd())
        results_parser.add_argument("--dataset", type=str, required=True)
        results_parser.add_argument("--model", type=str, default=None, choices=["codebert", "codet5"])
        results_parser.add_argument("--scenario", type=str, default=None, choices=MANIFEST_SCENARIO_CHOICES)
        results_parser.add_argument(
            "--bootstrap",
            type=int,
            default=0,
            help="Bootstrap resamples per run for 95%% confidence intervals (0 = off; 1000 takes hours for 70 runs).",
        )
        results_parser.add_argument(
            "--no-baselines", action="store_true", help="Leave the TF-IDF and length baselines out of the table."
        )

        ParserArgs._add_tuning_commands(subparsers)

        benchmark_parser = subparsers.add_parser(
            "benchmark-model",
            help="Measure throughput and peak VRAM of CodeBERT/CodeT5-small at full length and estimate run hours.",
        )
        benchmark_parser.add_argument("--project-root", type=Path, default=Path.cwd())
        benchmark_parser.add_argument("--dataset", type=str, required=True)
        benchmark_parser.add_argument("--model", type=str, required=True, choices=["codebert", "codet5"])
        benchmark_parser.add_argument(
            "--batch-sizes", type=str, default="1,2,4,8,16", help="Ascending micro-batch sizes; stops at the first OOM."
        )
        benchmark_parser.add_argument("--seq-len", type=int, default=512)
        benchmark_parser.add_argument("--steps", type=int, default=5, help="Timed steps per batch size.")
        benchmark_parser.add_argument("--epochs", type=int, default=3, help="Epochs assumed by the hour estimate.")
        benchmark_parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        benchmark_parser.add_argument("--gradient-checkpointing", action="store_true")

        return parser
