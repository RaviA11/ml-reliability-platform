from training.promote import evaluate_promotion_gate


def test_candidate_is_promoted_when_all_gates_pass() -> None:
    production_metrics = {
        "accuracy": 0.950,
        "f1_score": 0.950,
        "roc_auc": 0.980,
    }

    candidate_metrics = {
        "accuracy": 0.952,
        "f1_score": 0.951,
        "roc_auc": 0.982,
    }

    result = evaluate_promotion_gate(
        production_metrics=production_metrics,
        candidate_metrics=candidate_metrics,
    )

    assert result["promote"] is True
    assert all(result["gates"].values())


def test_candidate_is_rejected_when_accuracy_regresses() -> None:
    production_metrics = {
        "accuracy": 0.950,
        "f1_score": 0.950,
        "roc_auc": 0.980,
    }

    candidate_metrics = {
        "accuracy": 0.940,
        "f1_score": 0.952,
        "roc_auc": 0.982,
    }

    result = evaluate_promotion_gate(
        production_metrics=production_metrics,
        candidate_metrics=candidate_metrics,
    )

    assert result["promote"] is False
    assert result["gates"]["accuracy_is_safe"] is False


def test_candidate_is_rejected_without_meaningful_improvement() -> None:
    production_metrics = {
        "accuracy": 0.950,
        "f1_score": 0.950,
        "roc_auc": 0.980,
    }

    candidate_metrics = {
        "accuracy": 0.950,
        "f1_score": 0.950,
        "roc_auc": 0.980,
    }

    result = evaluate_promotion_gate(
        production_metrics=production_metrics,
        candidate_metrics=candidate_metrics,
    )

    assert result["promote"] is False
    assert (
        result["gates"]["improves_at_least_one_metric"]
        is False
    )