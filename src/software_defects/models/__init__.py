"""Models and baselines for defect prediction."""

# Re-export for backward compatibility
from software_defects.models.baselines import baseline_experiment, length_logreg, tfidf_logreg
from software_defects.models.evaluation import model_evaluator, results_report, run_registry
from software_defects.models.experiments import model_benchmark, training_experiment
from software_defects.models.training import classifier_config, classifier_trainer, length_bucket_loader
from software_defects.models.transformers import codebert_classifier, codet5_small_classifier
from software_defects.models.utils import checkpoint_pruner

__all__ = [
    # Baselines
    "baseline_experiment",
    "length_logreg",
    "tfidf_logreg",
    # Transformers
    "codebert_classifier",
    "codet5_small_classifier",
    # Training
    "classifier_config",
    "classifier_trainer",
    "length_bucket_loader",
    # Experiments
    "model_benchmark",
    "training_experiment",
    # Evaluation
    "model_evaluator",
    "results_report",
    "run_registry",
    # Utils
    "checkpoint_pruner",
]

