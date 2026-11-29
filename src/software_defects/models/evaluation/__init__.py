"""Evaluation and reporting (metrics, results, registry)."""

from software_defects.models.evaluation.model_evaluator import VAL_PR_AUC_TOLERANCE, EvalSplit, ModelEvaluator
from software_defects.models.evaluation.results_report import ResultsReport
from software_defects.models.evaluation.run_registry import (
    append_entry,
    entry_run_name,
    is_smoke_entry,
    latest_by_run,
    read_registry,
    run_name,
)

__all__ = [
    "EvalSplit",
    "ModelEvaluator",
    "VAL_PR_AUC_TOLERANCE",
    "ResultsReport",
    "append_entry",
    "entry_run_name",
    "is_smoke_entry",
    "latest_by_run",
    "read_registry",
    "run_name",
]

