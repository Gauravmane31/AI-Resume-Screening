import json

import pytest

from src.evaluator import (
    calculate_classification_metrics,
    evaluate_ranking,
    evaluate_skill_extraction,
    run_evaluation,
    validate_ground_truth,
)


def test_precision_recall_and_f1_calculations() -> None:
    metrics = calculate_classification_metrics(2, 1, 2)

    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 2
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(4 / 7)


def test_zero_division_returns_zero_metrics() -> None:
    assert calculate_classification_metrics(0, 0, 0) == {
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }


def test_micro_and_macro_averages_differ_with_unequal_skill_support() -> None:
    result = evaluate_skill_extraction(
        {"one": ["Python", "Java"], "two": ["Python"]},
        {"one": ["Python", "SQL"], "two": []},
    )

    assert result["counts"] == {
        "true_positives": 1,
        "false_positives": 1,
        "false_negatives": 2,
    }
    assert result["micro_average"]["precision"] == pytest.approx(0.5)
    assert result["micro_average"]["recall"] == pytest.approx(1 / 3)
    assert result["micro_average"]["f1"] == pytest.approx(0.4)
    assert result["macro_average"]["precision"] == pytest.approx(1 / 3)
    assert result["macro_average"]["recall"] == pytest.approx(1 / 6)
    assert result["macro_average"]["f1"] == pytest.approx(2 / 9)


def test_skill_report_lists_false_positive_and_false_negative_examples() -> None:
    result = evaluate_skill_extraction(
        {"candidate": ["Python"]},
        {"candidate": ["Java"]},
    )

    assert result["most_frequent_false_positives"] == [{"skill": "Java", "count": 1}]
    assert result["most_frequent_false_negatives"] == [
        {"skill": "Python", "count": 1}
    ]
    assert result["per_resume_errors"]["candidate"]["false_positives"] == ["Java"]


def test_ranking_metrics_use_independent_graded_relevance_labels() -> None:
    result = evaluate_ranking(
        {"jd": ["candidate_b", "candidate_c", "candidate_a"]},
        {"jd": {"candidate_a": 3, "candidate_b": 0, "candidate_c": 1}},
        k_values=(1, 2, 3),
    )

    assert result["mean_reciprocal_rank"] == pytest.approx(0.5)
    assert result["mean_precision_at_k"]["precision_at_1"] == pytest.approx(0)
    assert result["mean_precision_at_k"]["precision_at_2"] == pytest.approx(0.5)
    assert result["mean_ndcg"]["ndcg_at_3"] < 1
    assert result["per_query"]["jd"]["ranking"] == [
        "candidate_b",
        "candidate_c",
        "candidate_a",
    ]


def test_ranking_metric_is_zero_when_no_candidate_is_relevant() -> None:
    result = evaluate_ranking(
        {"jd": ["candidate_a", "candidate_b"]},
        {"jd": {"candidate_a": 0, "candidate_b": 0}},
    )

    assert result["mean_reciprocal_rank"] == 0
    assert result["mean_ndcg"]["ndcg_at_5"] == 0
    assert result["mean_precision_at_k"]["precision_at_1"] == 0


def test_ranking_rejects_invalid_relevance_labels() -> None:
    with pytest.raises(ValueError, match="non-negative integers"):
        evaluate_ranking(
            {"jd": ["candidate"]},
            {"jd": {"candidate": -1}},
        )


def test_ground_truth_requires_complete_valid_labels() -> None:
    validate_ground_truth(
        ["candidate"],
        {"candidate": ["Python"]},
        ["jd"],
        {"jd": {"candidate": 2}},
    )

    with pytest.raises(ValueError, match="cover every resume"):
        validate_ground_truth(
            ["candidate"],
            {"candidate": ["Python"]},
            ["jd"],
            {"jd": {}},
        )
    with pytest.raises(ValueError, match="Unknown canonical skill"):
        validate_ground_truth(
            ["candidate"],
            {"candidate": ["Unlisted Skill"]},
            ["jd"],
            {"jd": {"candidate": 2}},
        )


def test_evaluation_pipeline_generates_reports_and_plots(tmp_path) -> None:
    output_dir = tmp_path / "evaluation"
    result = run_evaluation(output_dir=output_dir)

    assert result["dataset_size"]["resumes"] == 15
    assert result["dataset_size"]["job_descriptions"] == 5
    assert result["dataset_size"]["candidate_jd_pairs"] == 75
    assert result["version_comparison"]["version_1_0_available"] is False
    assert result["skill_evaluation"]["micro_average"]["f1"] >= 0
    assert result["ranking_evaluation"]["mean_reciprocal_rank"] >= 0
    for filename in (
        "evaluation_summary.json",
        "evaluation_report.md",
        "skill_metrics.csv",
        "resume_errors.csv",
        "ranking_metrics.csv",
        "precision_vs_recall.png",
        "f1_by_skill_category.png",
        "skill_error_counts.png",
        "candidate_ranking_comparison.png",
    ):
        assert (output_dir / filename).is_file()
    summary = json.loads((output_dir / "evaluation_summary.json").read_text())
    assert summary["dataset_size"] == result["dataset_size"]
    markdown_report = (output_dir / "evaluation_report.md").read_text()
    assert "Mean NDCG@5:" in markdown_report
    assert "Mean Precision@5:" in markdown_report
