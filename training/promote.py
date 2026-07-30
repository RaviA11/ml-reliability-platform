from training.config import (
    MAXIMUM_ACCURACY_REGRESSION,
    MAXIMUM_F1_REGRESSION,
    MAXIMUM_ROC_AUC_REGRESSION,
    MINIMUM_ACCURACY,
    MINIMUM_F1_SCORE,
    MINIMUM_MEANINGFUL_IMPROVEMENT,
)


def evaluate_promotion_gate(
    production_metrics: dict[str, float],
    candidate_metrics: dict[str, float],
) -> dict:
    required_metrics = {
        "accuracy",
        "f1_score",
        "roc_auc",
    }

    missing_production_metrics = (
        required_metrics - production_metrics.keys()
    )

    missing_candidate_metrics = (
        required_metrics - candidate_metrics.keys()
    )

    if missing_production_metrics:
        raise ValueError(
            "Production metrics are missing: "
            f"{sorted(missing_production_metrics)}"
        )

    if missing_candidate_metrics:
        raise ValueError(
            "Candidate metrics are missing: "
            f"{sorted(missing_candidate_metrics)}"
        )

    metric_deltas = {
        metric: (
            candidate_metrics[metric]
            - production_metrics[metric]
        )
        for metric in required_metrics
    }

    passes_minimum_quality = (
        candidate_metrics["accuracy"]
        >= MINIMUM_ACCURACY
        and candidate_metrics["f1_score"]
        >= MINIMUM_F1_SCORE
    )

    accuracy_is_safe = (
        metric_deltas["accuracy"]
        >= -MAXIMUM_ACCURACY_REGRESSION
    )

    f1_is_safe = (
        metric_deltas["f1_score"]
        >= -MAXIMUM_F1_REGRESSION
    )

    roc_auc_is_safe = (
        metric_deltas["roc_auc"]
        >= -MAXIMUM_ROC_AUC_REGRESSION
    )

    improves_at_least_one_metric = any(
        delta >= MINIMUM_MEANINGFUL_IMPROVEMENT
        for delta in metric_deltas.values()
    )

    gates = {
        "passes_minimum_quality": (
            passes_minimum_quality
        ),
        "accuracy_is_safe": accuracy_is_safe,
        "f1_is_safe": f1_is_safe,
        "roc_auc_is_safe": roc_auc_is_safe,
        "improves_at_least_one_metric": (
            improves_at_least_one_metric
        ),
    }

    promote = all(gates.values())

    reasons: list[str] = []

    if not passes_minimum_quality:
        reasons.append(
            "Candidate does not meet the absolute "
            "accuracy and F1 requirements."
        )

    if not accuracy_is_safe:
        reasons.append(
            "Candidate accuracy regressed beyond "
            "the allowed tolerance."
        )

    if not f1_is_safe:
        reasons.append(
            "Candidate F1 score regressed beyond "
            "the allowed tolerance."
        )

    if not roc_auc_is_safe:
        reasons.append(
            "Candidate ROC-AUC regressed beyond "
            "the allowed tolerance."
        )

    if not improves_at_least_one_metric:
        reasons.append(
            "Candidate does not meaningfully improve "
            "any tracked metric."
        )

    if promote:
        reasons.append(
            "Candidate passed every promotion gate."
        )

    return {
        "promote": promote,
        "gates": gates,
        "metric_deltas": metric_deltas,
        "reasons": reasons,
    }