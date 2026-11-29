"""Aggregate the evaluated runs into the final results: tables, per-repository metrics, report and evidence."""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from software_defects.data.defectors.evaluation import DefectEvaluator
from software_defects.data.defectors.split_generator import GROUP_KFOLD_N_FOLDS, GROUP_KFOLD_SCENARIOS, SplitScenario
from software_defects.models.evaluation.model_evaluator import VAL_PR_AUC_TOLERANCE
from software_defects.models.evaluation.run_registry import is_smoke_entry, latest_by_run, read_registry, run_name
from software_defects.reporting.reporter import ReportWritter

if TYPE_CHECKING:
    from software_defects.config import DatasetConfig

METRICS = ["pr_auc", "f1", "mcc", "roc_auc"]
REPORT_SCENARIOS = [scenario for scenario in SplitScenario if scenario != SplitScenario.CROSS_DOMAIN_DEFAULT]
# Protocol: 3 seeds per non-fold scenario, 2 seeds per fold for Group K-Fold
SEEDS_PER_RUN, SEEDS_PER_FOLD, FIRST_SEED = 3, 2, 42
BASELINE_NAMES = {"tfidf": "TfidfLogRegBaseline", "length": "LengthLogRegBaseline"}


class ResultsReport:
    """Turn the evaluation registry and score files into the final results of the research.

    Replication unit: for Group K-Fold the seeds of a fold are averaged first, and the mean and standard deviation
    are taken over the 5 folds; for the other scenarios they are taken over the seeds.
    """

    def __init__(
        self,
        config: DatasetConfig,
        evaluation_registry_path: Path | None = None,
        training_registry_path: Path | None = None,
        prediction_dir: Path | None = None,
    ) -> None:
        """Initialize the report.

        Args:
            config: Dataset configuration.
            evaluation_registry_path: Evaluation registry (default: ``config.evaluation_registry_path``).
            training_registry_path: Training registry (default: ``config.run_registry_path``).
            prediction_dir: Directory of the per-run score files (default: ``config.prediction_dir``).
        """
        self._config = config
        self._evaluation_registry_path = Path(evaluation_registry_path or config.evaluation_registry_path)
        self._training_registry_path = Path(training_registry_path or config.run_registry_path)
        self._prediction_dir = Path(prediction_dir or config.prediction_dir)
        self._evaluator = DefectEvaluator()
        self._reporter = ReportWritter(
            config=config, domain_data="defectors", pipeline="model_evaluation", class_name="ModelEvaluation"
        )

    def run(
        self,
        models: list[str] | None = None,
        scenarios: list[str] | None = None,
        bootstrap: int = 0,
        include_baselines: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Build every table, save the CSV files and the Markdown report.

        Args:
            models: Transformer models to include (default: all that were evaluated).
            scenarios: Scenarios to include (default: all that were evaluated).
            bootstrap: Bootstrap resamples per run for the 95% confidence intervals; 0 skips them (slow for 70 runs).
            include_baselines: Add the TF-IDF and length baselines found in the baseline reports.

        Returns:
            The tables by name: ``runs``, ``summary``, ``coverage``, ``efficiency``, ``per_repo`` and, when asked
            for, ``bootstrap_ci`` and ``baselines``.

        Raises:
            ValueError: When no evaluated run matches.
        """
        runs = self._load_runs(models, scenarios)
        self._reporter.display_section("Final results")
        self._reporter.display_text(f"{len(runs)} evaluated runs from {self._evaluation_registry_path}")

        summary = self.summarize(runs)
        coverage = self.coverage(runs)
        efficiency = self.efficiency(runs)
        per_repo = self.per_repo(runs)
        tables = {"runs": runs, "summary": summary, "coverage": coverage, "efficiency": efficiency}
        if not per_repo.empty:
            tables["per_repo"] = per_repo
        if bootstrap > 0:
            tables["bootstrap_ci"] = self.bootstrap_intervals(runs, bootstrap)
        baselines = self._load_baselines(scenarios) if include_baselines else pd.DataFrame()
        baseline_summary = self.summarize(baselines) if not baselines.empty else pd.DataFrame()
        if not baselines.empty:
            tables["baselines"] = baselines

        self._reporter.display_table(self._display_summary(summary))
        for name, table in tables.items():
            self._reporter.save_csv(table, f"{name}.csv")
        self._reporter.save_text(self._markdown(tables, summary, baseline_summary, bootstrap), "results.md")
        self._reporter.update_summary(
            {
                "n_runs": len(runs),
                "models": sorted(runs["model"].unique()),
                "scenarios": sorted(runs["scenario"].unique()),
                "bootstrap_resamples": bootstrap,
                "missing_runs": int(coverage["missing"].sum()),
                "summary": json.loads(summary.to_json(orient="records")),
            }
        )
        self._reporter.save_reports(text_filename="results_console.txt", json_filename="results.json")
        return tables

    def summarize(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Mean and standard deviation per (model, scenario) over the replication unit."""
        rows = []
        for (model, scenario), group in runs.groupby(["model", "scenario"], sort=True):
            by_fold = SplitScenario(scenario) in GROUP_KFOLD_SCENARIOS
            units = group.groupby("fold")[[*METRICS, "prevalence_baseline_pr_auc"]].mean() if by_fold else group
            row = {
                "model": model,
                "scenario": scenario,
                "unit": "fold" if by_fold else "seed",
                "n_runs": len(group),
                "n_units": len(units),
            }
            for metric in [*METRICS, "prevalence_baseline_pr_auc"]:
                row[f"{metric}_mean"] = float(units[metric].mean())
                row[f"{metric}_std"] = float(units[metric].std(ddof=1)) if len(units) > 1 else float("nan")
            rows.append(row)
        return pd.DataFrame(rows)

    def coverage(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Expected vs. evaluated runs per (model, scenario), with the names of the missing ones."""
        rows = []
        present = set(zip(runs["model"], runs["scenario"], runs["fold"], runs["seed"], strict=True))
        for model in sorted(runs["model"].unique()):
            for scenario in REPORT_SCENARIOS:
                expected = self._expected_runs(model, scenario)
                found = [key for key in expected if key in present]
                missing = [run_name(*key) for key in expected if key not in present]
                rows.append(
                    {
                        "model": model,
                        "scenario": scenario.value,
                        "expected": len(expected),
                        "evaluated": len(found),
                        "missing": len(missing),
                        "missing_runs": ";".join(missing),
                    }
                )
        return pd.DataFrame(rows)

    def efficiency(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Training and inference cost per model (P5.3): means over its runs."""
        training = {
            name: entry
            for name, entry in latest_by_run(
                [e for e in read_registry(self._training_registry_path) if not is_smoke_entry(e)]
            ).items()
        }
        rows = []
        for model, group in runs.groupby("model", sort=True):
            entries = [training[name] for name in group["run_name"] if name in training]
            frame = pd.DataFrame(entries) if entries else pd.DataFrame()

            def mean_of(column: str, source: pd.DataFrame = frame) -> float:
                return (
                    float(source[column].mean()) if column in source and source[column].notna().any() else float("nan")
                )

            rows.append(
                {
                    "model": model,
                    "n_runs": len(group),
                    "n_parameters": mean_of("n_parameters"),
                    "train_hours_per_run": mean_of("train_seconds") / 3600,
                    "train_samples_per_second": mean_of("throughput_samples_per_second"),
                    "train_peak_vram_mib": mean_of("peak_vram_mib"),
                    "inference_ms_per_sample": float(group["inference_ms_per_sample"].mean()),
                    "inference_peak_vram_mib": float(group["inference_peak_vram_mib"].mean()),
                    "best_checkpoint_mb": float(group["best_checkpoint_bytes"].mean() / 2**20),
                }
            )
        return pd.DataFrame(rows)

    def per_repo(self, runs: pd.DataFrame) -> pd.DataFrame:
        """Test metrics per repository from the saved scores, using each run's validation threshold."""
        frames = []
        for run in runs.itertuples():
            path = self._scores_file(run.run_name)
            if path is None:
                self._reporter.display_warning(f"No score file for {run.run_name}; skipped in the per-repo table.")
                continue
            scores = pd.read_parquet(path)
            test = scores[scores["split"] == "test"].astype({"repo": str})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                by_repo = self._evaluator.calculate_per_repo_metrics(test, "score", threshold=run.threshold)
            frames.append(
                pd.DataFrame(
                    [
                        {
                            "model": run.model,
                            "scenario": run.scenario,
                            "fold": run.fold,
                            "seed": run.seed,
                            "repo": repo,
                            "n_test": int((test["repo"] == repo).sum()),
                            "prevalence": metrics.prevalence,
                            "pr_auc": metrics.pr_auc,
                            "f1": metrics.f1,
                            "mcc": metrics.mcc,
                            "roc_auc": metrics.roc_auc,
                        }
                        for repo, metrics in by_repo.items()
                    ]
                )
            )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def bootstrap_intervals(self, runs: pd.DataFrame, n_bootstrap: int) -> pd.DataFrame:
        """95% bootstrap confidence intervals of the test metrics of every run (P5.7), from the saved scores."""
        rows = []
        for run in runs.itertuples():
            path = self._scores_file(run.run_name)
            if path is None:
                continue
            scores = pd.read_parquet(path)
            test = scores[scores["split"] == "test"]
            ci = self._evaluator.calculate_bootstrap_ci(
                test["label"].to_numpy(), test["score"].to_numpy(), n_bootstrap=n_bootstrap, threshold=run.threshold
            )
            row = {"model": run.model, "scenario": run.scenario, "fold": run.fold, "seed": run.seed}
            for metric, (low, high) in ci.items():
                row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = low, high
            rows.append(row)
        return pd.DataFrame(rows)

    def _load_runs(self, models: list[str] | None, scenarios: list[str] | None) -> pd.DataFrame:
        """Latest non-smoke evaluation entry per run, filtered and sorted."""
        entries = [e for e in read_registry(self._evaluation_registry_path) if not is_smoke_entry(e)]
        runs = pd.DataFrame(list(latest_by_run(entries).values()))
        if runs.empty:
            raise ValueError(
                f"No evaluated runs in {self._evaluation_registry_path}. "
                "Run `train` (it evaluates by default) or `evaluate` first."
            )
        if models:
            runs = runs[runs["model"].isin(models)]
        if scenarios:
            runs = runs[runs["scenario"].isin(scenarios)]
        if runs.empty:
            raise ValueError("No evaluated runs match the requested --model/--scenario.")
        return runs.sort_values(["model", "scenario", "fold", "seed"]).reset_index(drop=True)

    def _scores_file(self, name: str) -> Path | None:
        path = self._prediction_dir / f"{name}.parquet"
        return path if path.is_file() else None

    @staticmethod
    def _expected_runs(model: str, scenario: SplitScenario) -> list[tuple[str, str, int, int]]:
        if scenario in GROUP_KFOLD_SCENARIOS:
            return [
                (model, scenario.value, fold, FIRST_SEED + offset)
                for fold in range(GROUP_KFOLD_N_FOLDS)
                for offset in range(SEEDS_PER_FOLD)
            ]
        return [(model, scenario.value, 0, FIRST_SEED + offset) for offset in range(SEEDS_PER_RUN)]

    def _load_baselines(self, scenarios: list[str] | None) -> pd.DataFrame:
        """Latest plain baseline run (no repo exclusion, no train-size equalization) per (baseline, scenario)."""
        report_root = self._config.artifacts_dir / "report" / "defectors" / "baseline"
        latest: dict[tuple[str, str], tuple[str, pd.DataFrame]] = {}
        for csv_path in sorted(report_root.glob("*/*/baseline_results.csv")) if report_root.exists() else []:
            frame = pd.read_csv(csv_path)
            if frame.empty or not {"model", "scenario", *METRICS}.issubset(frame.columns):
                continue
            scenario = str(frame["scenario"].iloc[0])
            summary_path = csv_path.parent / f"baseline_{scenario}.json"
            if summary_path.exists():
                info = json.loads(summary_path.read_text(encoding="utf-8"))
                if info.get("exclude_repos") or info.get("equalize_train_size"):
                    continue
            key = (str(frame["model"].iloc[0]), scenario)
            stamp = csv_path.parent.name
            if key not in latest or stamp >= latest[key][0]:
                latest[key] = (stamp, frame)
        frames = [frame for (_, scenario), (_, frame) in latest.items() if not scenarios or scenario in scenarios]
        if not frames:
            return pd.DataFrame()
        baselines = pd.concat(frames, ignore_index=True)
        if "prevalence_baseline_pr_auc" not in baselines:
            baselines["prevalence_baseline_pr_auc"] = np.nan
        return baselines

    @staticmethod
    def _pm(mean: float, std: float, digits: int = 3) -> str:
        if pd.isna(mean):
            return "n/a"
        return f"{mean:.{digits}f}" if pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"

    def _display_summary(self, summary: pd.DataFrame) -> pd.DataFrame:
        table = summary[["model", "scenario", "n_runs"]].copy()
        for metric in METRICS:
            table[metric] = [
                self._pm(m, s) for m, s in zip(summary[f"{metric}_mean"], summary[f"{metric}_std"], strict=True)
            ]
        return table

    @staticmethod
    def _md_table(frame: pd.DataFrame) -> str:
        header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
        divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
        body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.itertuples(index=False)]
        return "\n".join([header, divider, *body])

    def _markdown(
        self, tables: dict[str, pd.DataFrame], summary: pd.DataFrame, baseline_summary: pd.DataFrame, bootstrap: int
    ) -> str:
        runs, coverage, efficiency = tables["runs"], tables["coverage"], tables["efficiency"]
        combined = pd.concat([summary, baseline_summary], ignore_index=True) if not baseline_summary.empty else summary
        main = self._display_summary(combined)
        main.insert(3, "prevalence PR-AUC", [self._pm(m, np.nan) for m in combined["prevalence_baseline_pr_auc_mean"]])
        main = main.sort_values(["scenario", "model"]).reset_index(drop=True)

        eff = pd.DataFrame(
            {
                "model": efficiency["model"],
                "params (M)": (efficiency["n_parameters"] / 1e6).round(1),
                "train h/run": efficiency["train_hours_per_run"].round(2),
                "train samples/s": efficiency["train_samples_per_second"].round(1),
                "train peak VRAM (MiB)": efficiency["train_peak_vram_mib"].round(0),
                "inference ms/sample": efficiency["inference_ms_per_sample"].round(2),
                "best.pt (MB)": efficiency["best_checkpoint_mb"].round(0),
            }
        )
        cov = coverage[["model", "scenario", "expected", "evaluated", "missing"]]
        missing = coverage[coverage["missing"] > 0]
        with_hash = int(runs["best_checkpoint_sha256"].notna().sum())
        mismatch = runs[(runs["val_pr_auc"] - runs["val_pr_auc_training"]).abs().fillna(0) > VAL_PR_AUC_TOLERANCE]
        commits = sorted(c for c in runs["git_commit"].dropna().unique())
        lines = [
            "# Defect prediction results",
            "",
            f"Generated {datetime.now().isoformat(timespec='seconds')} from `{self._evaluation_registry_path.name}` "
            f"({len(runs)} evaluated runs).",
            "",
            "## Method",
            "",
            "- Every run is fine-tuned on the train split; the epoch with the best validation PR-AUC is kept.",
            "- The decision threshold maximizes F1 on the validation split and is applied unchanged to the test split.",
            "- Test metrics were computed once per run, after training; the test split never influenced selection.",
            "- Mean ± standard deviation: over seeds (non-fold scenarios) or over the 5 folds with seeds averaged "
            "per fold (Group K-Fold).",
            "- `prevalence PR-AUC` is the PR-AUC of a random classifier (test defect rate); a model must beat it.",
            "",
            "## Test results",
            "",
            self._md_table(main),
            "",
            "## Training and inference cost",
            "",
            self._md_table(eff),
            "",
            "## Coverage of the protocol",
            "",
            self._md_table(cov),
        ]
        if not missing.empty:
            lines += ["", "Missing runs:", ""] + [
                f"- {name}" for text in missing["missing_runs"] for name in text.split(";")
            ]
        lines += [
            "",
            "## Evidence",
            "",
            f"- Per-run metrics, thresholds and checkpoint hashes: `{self._evaluation_registry_path}`",
            f"- Per-sample validation/test scores (one file per run, enough to recompute every metric): "
            f"`{self._prediction_dir}`",
            f"- Training logs, seeds and configurations: `{self._training_registry_path}`",
            f"- Runs with a recorded SHA-256 of the evaluated checkpoint: {with_hash} of {len(runs)}",
            f"- Runs whose recomputed validation PR-AUC differs from the training log by more than "
            f"{VAL_PR_AUC_TOLERANCE}: {len(mismatch)}",
            f"- Evaluation commits: {', '.join(c[:10] for c in commits) if commits else 'unknown'}",
            "- Per-repository metrics: `per_repo.csv`; per-run table: `runs.csv`.",
        ]
        if bootstrap:
            lines.append(f"- 95% bootstrap confidence intervals ({bootstrap} resamples per run): `bootstrap_ci.csv`.")
        if not baseline_summary.empty:
            lines.append(
                "- Baseline rows come from the latest plain baseline reports (`artifacts/report/defectors/baseline`)."
            )
        return "\n".join(lines) + "\n"
