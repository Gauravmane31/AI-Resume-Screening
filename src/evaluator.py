"""Reproducible evaluation for skill extraction and candidate ranking."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from src.matcher import match_resumes
from src.skill_extractor import SKILL_ALIASES, SKILLS_BY_CATEGORY, extract_skill_evidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "evaluation"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"
SKILL_CATEGORY = {
    skill: category
    for category, skills in SKILLS_BY_CATEGORY.items()
    for skill in skills
}
EVALUATION_LIMITATIONS = [
    "The dataset is small, synthetic, and intentionally constructed; its scores do not estimate real-world hiring or resume-screening accuracy.",
    "Skill labels represent manually reviewed literal mentions and do not assess proficiency, context quality, or skill equivalence.",
    "Ranking labels are subjective ordinal judgments for these synthetic profiles and job descriptions; other reviewers may label relevance differently.",
    "MRR considers only the first relevant candidate, NDCG uses graded labels and position discounts, and Precision@K treats every positive relevance grade as relevant.",
    "The current benchmark evaluates the existing ranking order; it does not establish that the 70/30 score is calibrated or fair.",
]


def calculate_classification_metrics(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> dict[str, int | float]:
    """Calculate precision, recall and F1, returning zero for undefined ratios."""
    for name, value in (
        ("true_positives", true_positives),
        ("false_positives", false_positives),
        ("false_negatives", false_negatives),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer.")

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_ground_truth(
    resume_ids: Iterable[str],
    skill_labels: Mapping[str, Sequence[str]],
    jd_ids: Iterable[str],
    relevance_labels: Mapping[str, Mapping[str, int]],
) -> None:
    """Validate that manually curated labels cover the evaluation corpus exactly."""
    expected_resumes = set(resume_ids)
    if set(skill_labels) != expected_resumes:
        missing = sorted(expected_resumes - set(skill_labels))
        extra = sorted(set(skill_labels) - expected_resumes)
        raise ValueError(
            f"Skill ground truth must cover every resume exactly; "
            f"missing={missing}, extra={extra}."
        )

    valid_skills = set(SKILL_ALIASES)
    for resume_id, labels in skill_labels.items():
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
            raise ValueError(f"Skill labels for {resume_id} must be a list.")
        if any(not isinstance(skill, str) or skill not in valid_skills for skill in labels):
            raise ValueError(f"Unknown canonical skill label in {resume_id}.")
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate skill labels in {resume_id}.")

    expected_jds = set(jd_ids)
    if set(relevance_labels) != expected_jds:
        missing = sorted(expected_jds - set(relevance_labels))
        extra = sorted(set(relevance_labels) - expected_jds)
        raise ValueError(
            f"Ranking ground truth must cover every JD exactly; "
            f"missing={missing}, extra={extra}."
        )
    for jd_id, labels in relevance_labels.items():
        if set(labels) != expected_resumes:
            missing = sorted(expected_resumes - set(labels))
            extra = sorted(set(labels) - expected_resumes)
            raise ValueError(
                f"Ranking labels for {jd_id} must cover every resume; "
                f"missing={missing}, extra={extra}."
            )
        for candidate_id, relevance in labels.items():
            if (
                isinstance(relevance, bool)
                or not isinstance(relevance, int)
                or relevance < 0
            ):
                raise ValueError(
                    f"Relevance for {jd_id}/{candidate_id} must be a "
                    "non-negative integer."
                )


def evaluate_skill_extraction(
    gold_labels: Mapping[str, Sequence[str]],
    predictions: Mapping[str, Iterable[str]],
) -> dict[str, object]:
    """Compute exact canonical-skill extraction metrics and per-item errors."""
    if set(gold_labels) != set(predictions):
        raise ValueError("Gold labels and predictions must cover the same resumes.")

    counts_by_skill: dict[str, Counter[str]] = {}
    per_resume: dict[str, dict[str, list[str]]] = {}
    totals: Counter[str] = Counter()
    all_skills: set[str] = set()

    for resume_id in sorted(gold_labels):
        gold = set(gold_labels[resume_id])
        predicted = set(predictions[resume_id])
        true = gold & predicted
        false_positive = predicted - gold
        false_negative = gold - predicted
        per_resume[resume_id] = {
            "true_positives": sorted(true),
            "false_positives": sorted(false_positive),
            "false_negatives": sorted(false_negative),
        }
        all_skills.update(gold | predicted)
        totals.update(
            {
                "true_positives": len(true),
                "false_positives": len(false_positive),
                "false_negatives": len(false_negative),
            }
        )
        for skill in gold | predicted:
            skill_counts = counts_by_skill.setdefault(skill, Counter())
            skill_counts["true_positives"] += skill in true
            skill_counts["false_positives"] += skill in false_positive
            skill_counts["false_negatives"] += skill in false_negative

    per_skill: dict[str, dict[str, object]] = {}
    for skill in sorted(all_skills):
        counts = counts_by_skill[skill]
        metrics = calculate_classification_metrics(
            counts["true_positives"],
            counts["false_positives"],
            counts["false_negatives"],
        )
        per_skill[skill] = {
            "category": SKILL_CATEGORY.get(skill, "Uncategorized"),
            **metrics,
            "gold_support": counts["true_positives"] + counts["false_negatives"],
            "predicted_support": counts["true_positives"] + counts["false_positives"],
        }

    micro = calculate_classification_metrics(
        totals["true_positives"],
        totals["false_positives"],
        totals["false_negatives"],
    )
    macro = {
        metric: (
            sum(float(skill[metric]) for skill in per_skill.values()) / len(per_skill)
            if per_skill
            else 0.0
        )
        for metric in ("precision", "recall", "f1")
    }
    category_counts: dict[str, Counter[str]] = {}
    for skill, metrics in per_skill.items():
        category = str(metrics["category"])
        counts = category_counts.setdefault(category, Counter())
        for count_name in ("true_positives", "false_positives", "false_negatives"):
            counts[count_name] += int(metrics[count_name])
    by_category = {
        category: calculate_classification_metrics(
            counts["true_positives"],
            counts["false_positives"],
            counts["false_negatives"],
        )
        for category, counts in sorted(category_counts.items())
    }

    false_positive_frequency = Counter(
        skill
        for resume_errors in per_resume.values()
        for skill in resume_errors["false_positives"]
    )
    false_negative_frequency = Counter(
        skill
        for resume_errors in per_resume.values()
        for skill in resume_errors["false_negatives"]
    )
    return {
        "counts": dict(totals),
        "micro_average": micro,
        "macro_average": macro,
        "per_skill": per_skill,
        "by_category": by_category,
        "per_resume_errors": per_resume,
        "most_frequent_false_positives": [
            {"skill": skill, "count": count}
            for skill, count in false_positive_frequency.most_common()
        ],
        "most_frequent_false_negatives": [
            {"skill": skill, "count": count}
            for skill, count in false_negative_frequency.most_common()
        ],
    }


def _dcg(relevances: Sequence[int], k: int) -> float:
    return sum(
        (2**relevance - 1) / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances[:k], start=1)
    )


def evaluate_ranking(
    rankings: Mapping[str, Sequence[str]],
    relevance_labels: Mapping[str, Mapping[str, int]],
    *,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, object]:
    """Measure ranked candidate lists against independent graded relevance labels."""
    if set(rankings) != set(relevance_labels):
        raise ValueError("Rankings and relevance labels must cover the same job IDs.")
    if not k_values or any(
        isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_values
    ):
        raise ValueError("k_values must contain positive integers.")

    per_query: dict[str, dict[str, object]] = {}
    reciprocal_ranks: list[float] = []
    ndcg_values: dict[int, list[float]] = {k: [] for k in k_values}
    precision_values: dict[int, list[float]] = {k: [] for k in k_values}
    for jd_id in sorted(rankings):
        ranked_candidates = list(rankings[jd_id])
        labels = relevance_labels[jd_id]
        if len(ranked_candidates) != len(set(ranked_candidates)):
            raise ValueError(f"Ranking for {jd_id} contains duplicate candidates.")
        if set(ranked_candidates) != set(labels):
            raise ValueError(f"Ranking for {jd_id} and relevance labels differ.")
        if any(
            isinstance(relevance_score, bool)
            or not isinstance(relevance_score, int)
            or relevance_score < 0
            for relevance_score in labels.values()
        ):
            raise ValueError(
                f"Relevance labels for {jd_id} must be non-negative integers."
            )
        relevance = [labels[candidate] for candidate in ranked_candidates]
        first_relevant_rank = next(
            (rank for rank, score in enumerate(relevance, start=1) if score > 0),
            None,
        )
        reciprocal_rank = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
        reciprocal_ranks.append(reciprocal_rank)
        query_metrics: dict[str, object] = {
            "ranking": ranked_candidates,
            "first_relevant_rank": first_relevant_rank,
            "reciprocal_rank": reciprocal_rank,
        }
        ideal_relevance = sorted(
            labels.values(),
            reverse=True,
        )
        for k in k_values:
            ideal_dcg = _dcg(ideal_relevance, k)
            ndcg = _dcg(relevance, k) / ideal_dcg if ideal_dcg else 0.0
            precision = sum(score > 0 for score in relevance[:k]) / k
            ndcg_values[k].append(ndcg)
            precision_values[k].append(precision)
            query_metrics[f"ndcg_at_{k}"] = ndcg
            query_metrics[f"precision_at_{k}"] = precision
        per_query[jd_id] = query_metrics

    average = lambda values: sum(values) / len(values) if values else 0.0
    return {
        "mean_reciprocal_rank": average(reciprocal_ranks),
        "mean_ndcg": {f"ndcg_at_{k}": average(values) for k, values in ndcg_values.items()},
        "mean_precision_at_k": {
            f"precision_at_{k}": average(values)
            for k, values in precision_values.items()
        },
        "per_query": per_query,
    }


def _read_dataset(data_dir: Path) -> tuple[dict[str, str], dict[str, str], dict[str, object]]:
    resume_dir = data_dir / "synthetic_resumes"
    jd_dir = data_dir / "evaluation_jds"
    ground_truth_dir = data_dir / "ground_truth"
    resumes = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(resume_dir.glob("*.txt"))
    }
    job_descriptions = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(jd_dir.glob("*.txt"))
    }
    if not resumes or not job_descriptions:
        raise ValueError(f"No resumes or job descriptions found under {data_dir}.")
    skill_ground_truth = json.loads(
        (ground_truth_dir / "skill_labels.json").read_text(encoding="utf-8")
    )
    ranking_ground_truth = json.loads(
        (ground_truth_dir / "ranking_labels.json").read_text(encoding="utf-8")
    )
    return resumes, job_descriptions, {
        "skills": skill_ground_truth,
        "ranking": ranking_ground_truth,
    }


def _write_skill_reports(skill_metrics: Mapping[str, object], output_dir: Path) -> None:
    per_skill = skill_metrics["per_skill"]
    assert isinstance(per_skill, Mapping)
    with (output_dir / "skill_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = [
            "skill",
            "category",
            "true_positives",
            "false_positives",
            "false_negatives",
            "precision",
            "recall",
            "f1",
            "gold_support",
            "predicted_support",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for skill, metrics in per_skill.items():
            writer.writerow({"skill": skill, **metrics})

    with (output_dir / "resume_errors.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["resume_id", "error_type", "skill"])
        errors = skill_metrics["per_resume_errors"]
        assert isinstance(errors, Mapping)
        for resume_id, record in errors.items():
            for error_type in ("false_positives", "false_negatives"):
                for skill in record[error_type]:
                    writer.writerow([resume_id, error_type, skill])


def _generate_plots(result: Mapping[str, object], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    skill_metrics = result["skill_evaluation"]
    assert isinstance(skill_metrics, Mapping)
    per_skill = skill_metrics["per_skill"]
    categories = skill_metrics["by_category"]
    assert isinstance(per_skill, Mapping) and isinstance(categories, Mapping)

    fig, axis = plt.subplots(figsize=(8, 6))
    for skill, metrics in per_skill.items():
        axis.scatter(metrics["recall"], metrics["precision"], alpha=0.75)
        if metrics["gold_support"] or metrics["predicted_support"]:
            axis.annotate(skill, (metrics["recall"], metrics["precision"]), fontsize=7)
    axis.set(xlabel="Recall", ylabel="Precision", title="Per-skill precision vs recall")
    axis.set_xlim(-0.05, 1.05)
    axis.set_ylim(-0.05, 1.05)
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "precision_vs_recall.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    category_names = list(categories)
    category_f1 = [categories[name]["f1"] for name in category_names]
    axis.bar(category_names, category_f1, color="#4472C4")
    axis.set(ylabel="F1-score", title="Skill extraction F1 by category", ylim=(0, 1.05))
    axis.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    fig.savefig(output_dir / "f1_by_skill_category.png", dpi=150)
    plt.close(fig)

    false_positives = skill_metrics["most_frequent_false_positives"]
    false_negatives = skill_metrics["most_frequent_false_negatives"]
    top_skills = list(
        dict.fromkeys(
            [entry["skill"] for entry in false_positives[:8]]
            + [entry["skill"] for entry in false_negatives[:8]]
        )
    )
    fp_counts = {entry["skill"]: entry["count"] for entry in false_positives}
    fn_counts = {entry["skill"]: entry["count"] for entry in false_negatives}
    fig, axis = plt.subplots(figsize=(10, 5))
    positions = range(len(top_skills))
    axis.bar(
        [position - 0.2 for position in positions],
        [fp_counts.get(skill, 0) for skill in top_skills],
        width=0.4,
        label="False positives",
    )
    axis.bar(
        [position + 0.2 for position in positions],
        [fn_counts.get(skill, 0) for skill in top_skills],
        width=0.4,
        label="False negatives",
    )
    axis.set_xticks(list(positions), top_skills, rotation=30, ha="right")
    axis.set(ylabel="Count", title="False-positive and false-negative counts")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "skill_error_counts.png", dpi=150)
    plt.close(fig)

    ranking = result["ranking_evaluation"]
    assert isinstance(ranking, Mapping)
    per_query = ranking["per_query"]
    assert isinstance(per_query, Mapping)
    fig, axes = plt.subplots(
        len(per_query),
        1,
        figsize=(10, max(3, len(per_query) * 2.8)),
        squeeze=False,
    )
    relevance = result["relevance_labels"]
    assert isinstance(relevance, Mapping)
    for axis, (jd_id, query) in zip(axes[:, 0], per_query.items()):
        labels = relevance[jd_id]
        system_order = query["ranking"]
        ideal_order = sorted(labels, key=lambda candidate: (-labels[candidate], candidate))
        ideal_rank = {candidate: index for index, candidate in enumerate(ideal_order, start=1)}
        axis.scatter(
            [ideal_rank[candidate] for candidate in system_order],
            list(range(1, len(system_order) + 1)),
            c=[labels[candidate] for candidate in system_order],
            cmap="viridis",
            vmin=0,
            vmax=3,
            s=35,
        )
        axis.plot(
            [1, len(system_order)],
            [1, len(system_order)],
            linestyle="--",
            color="gray",
            linewidth=1,
        )
        axis.set(
            xlabel="Ideal rank from manual labels",
            ylabel="System rank",
            title=jd_id.replace("_", " "),
            xlim=(0.5, len(system_order) + 0.5),
            ylim=(len(system_order) + 0.5, 0.5),
        )
        axis.grid(alpha=0.2)
    fig.suptitle("System candidate ranks vs manually labeled ideal ranks", y=1.01)
    fig.tight_layout()
    fig.savefig(output_dir / "candidate_ranking_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(result: Mapping[str, object], output_dir: Path) -> None:
    skill = result["skill_evaluation"]
    ranking = result["ranking_evaluation"]
    assert isinstance(skill, Mapping) and isinstance(ranking, Mapping)
    micro = skill["micro_average"]
    macro = skill["macro_average"]
    lines = [
        "# Synthetic Evaluation Report",
        "",
        f"- Resumes: {result['dataset_size']['resumes']}",
        f"- Job descriptions: {result['dataset_size']['job_descriptions']}",
        f"- Candidate-JD labels: {result['dataset_size']['candidate_jd_pairs']}",
        "",
        "## Skill extraction",
        "",
        "| Metric | Micro average | Macro average |",
        "| --- | ---: | ---: |",
        f"| Precision | {micro['precision']:.4f} | {macro['precision']:.4f} |",
        f"| Recall | {micro['recall']:.4f} | {macro['recall']:.4f} |",
        f"| F1 | {micro['f1']:.4f} | {macro['f1']:.4f} |",
        "",
        f"Counts: TP={skill['counts']['true_positives']}, "
        f"FP={skill['counts']['false_positives']}, "
        f"FN={skill['counts']['false_negatives']}.",
        "",
        "### Per-skill metrics",
        "",
        "| Skill | Category | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for skill_name, metrics in skill["per_skill"].items():
        lines.append(
            f"| {skill_name} | {metrics['category']} | {metrics['true_positives']} | "
            f"{metrics['false_positives']} | {metrics['false_negatives']} | "
            f"{metrics['precision']:.3f} | {metrics['recall']:.3f} | "
            f"{metrics['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Ranking quality",
            "",
            f"- MRR: {ranking['mean_reciprocal_rank']:.4f}",
        ]
    )
    for metric, value in ranking["mean_ndcg"].items():
        cutoff = metric.removeprefix("ndcg_at_")
        lines.append(f"- Mean NDCG@{cutoff}: {value:.4f}")
    for metric, value in ranking["mean_precision_at_k"].items():
        cutoff = metric.removeprefix("precision_at_")
        lines.append(f"- Mean Precision@{cutoff}: {value:.4f}")
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "These results describe only this small synthetic benchmark. They do not establish real-world hiring accuracy, candidate quality, calibration, or fairness.",
            "",
            "- Precision is the share of extracted labels that are correct; recall is the share of gold labels recovered; F1 is their harmonic mean.",
            "- Macro averages weight each skill equally; micro averages pool all skill decisions and therefore favor frequent labels.",
            "- MRR rewards placing the first relevant candidate early but ignores the remainder of the ranking.",
            "- NDCG rewards highly relevant candidates near the top using graded labels and logarithmic rank discounts.",
            "- Precision@K counts any positive relevance label as relevant and does not distinguish relevance grades.",
            "",
            "## Version comparison",
            "",
            "Version 1.0 source/history is not present in this workspace, so no Version 1.0 benchmark result is reported.",
            "",
            "## Frequent extraction errors",
            "",
            "False positives: "
            + (
                ", ".join(
                    f"{item['skill']} ({item['count']})"
                    for item in skill["most_frequent_false_positives"][:10]
                )
                or "none"
            ),
            "",
            "False negatives: "
            + (
                ", ".join(
                    f"{item['skill']} ({item['count']})"
                    for item in skill["most_frequent_false_negatives"][:10]
                )
                or "none"
            ),
            "",
        ]
    )
    (output_dir / "evaluation_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_evaluation(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict[str, object]:
    """Run the full skill and ranking benchmark and write JSON/CSV/plot reports."""
    data_path = Path(data_dir)
    reports_path = Path(output_dir)
    resumes, job_descriptions, ground_truth = _read_dataset(data_path)
    skill_labels = ground_truth["skills"]["labels"]
    relevance_labels = ground_truth["ranking"]["relevance"]
    validate_ground_truth(
        resumes,
        skill_labels,
        job_descriptions,
        relevance_labels,
    )

    predictions = {
        resume_id: {
            item["skill"] for item in extract_skill_evidence(resume_text)
        }
        for resume_id, resume_text in resumes.items()
    }
    skill_evaluation = evaluate_skill_extraction(skill_labels, predictions)
    rankings: dict[str, list[str]] = {}
    for jd_id, jd_text in job_descriptions.items():
        ranked = match_resumes(jd_text, resumes)
        rankings[jd_id] = [
            Path(candidate["candidate_filename"]).stem for candidate in ranked
        ]
    ranking_evaluation = evaluate_ranking(rankings, relevance_labels)

    result: dict[str, object] = {
        "dataset_size": {
            "resumes": len(resumes),
            "job_descriptions": len(job_descriptions),
            "candidate_jd_pairs": sum(len(labels) for labels in relevance_labels.values()),
            "skill_labels": sum(len(labels) for labels in skill_labels.values()),
        },
        "skill_evaluation": skill_evaluation,
        "ranking_evaluation": ranking_evaluation,
        "relevance_labels": relevance_labels,
        "version_comparison": {
            "version_1_0_available": False,
            "reason": "No Version 1.0 implementation or Git history is available in this workspace.",
        },
        "limitations": EVALUATION_LIMITATIONS,
        "ground_truth_method": {
            "skills": ground_truth["skills"]["labeling_method"],
            "ranking": ground_truth["ranking"]["labeling_method"],
        },
    }
    reports_path.mkdir(parents=True, exist_ok=True)
    (reports_path / "evaluation_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_skill_reports(skill_evaluation, reports_path)
    with (reports_path / "ranking_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["job_description", "first_relevant_rank", "reciprocal_rank", "ndcg_at_5", "precision_at_5"]
        )
        for jd_id, metrics in ranking_evaluation["per_query"].items():
            writer.writerow(
                [
                    jd_id,
                    metrics["first_relevant_rank"],
                    metrics["reciprocal_rank"],
                    metrics["ndcg_at_5"],
                    metrics["precision_at_5"],
                ]
            )
    _write_markdown_report(result, reports_path)
    _generate_plots(result, reports_path)
    return result


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps({
        "dataset_size": report["dataset_size"],
        "micro_average": report["skill_evaluation"]["micro_average"],
        "macro_average": report["skill_evaluation"]["macro_average"],
        "ranking": {
            "mrr": report["ranking_evaluation"]["mean_reciprocal_rank"],
            "ndcg": report["ranking_evaluation"]["mean_ndcg"],
            "precision_at_k": report["ranking_evaluation"]["mean_precision_at_k"],
        },
        "reports_directory": str(DEFAULT_REPORT_DIR),
    }, indent=2))
