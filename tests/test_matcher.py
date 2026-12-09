import pytest

from src.matcher import match_resumes


def test_matching_scores_and_candidate_ranking() -> None:
    results = match_resumes(
        "Python",
        {
            "partial.pdf": "Java",
            "strong.pdf": "Python",
        },
    )

    assert [result["candidate_filename"] for result in results] == [
        "strong.pdf",
        "partial.pdf",
    ]
    assert results[0]["tfidf_score"] == pytest.approx(100.0)
    assert results[0]["skill_match_score"] == pytest.approx(100.0)
    assert results[0]["overall_match_score"] == pytest.approx(100.0)
    assert results[0]["matching_skills"] == ["Python"]
    assert results[0]["missing_skills"] == []
    assert results[1]["overall_match_score"] == pytest.approx(0.0)


def test_jd_without_detected_skills_has_zero_skill_score() -> None:
    results = match_resumes(
        "Experienced analytical engineer",
        {"candidate.pdf": "Experienced analytical engineer"},
    )

    assert results[0]["skill_match_score"] == 0.0
    assert results[0]["overall_match_score"] == pytest.approx(70.0)
    assert results[0]["matching_skills"] == []
    assert results[0]["missing_skills"] == []


def test_empty_resume_collection_returns_no_results() -> None:
    assert match_resumes("Python developer", {}) == []


def test_empty_job_description_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        match_resumes(" ", {"candidate.pdf": "Python"})


def test_empty_resume_text_gets_zero_scores() -> None:
    results = match_resumes("Python", {"empty.pdf": ""})

    assert results[0]["tfidf_score"] == 0.0
    assert results[0]["skill_match_score"] == 0.0
    assert results[0]["overall_match_score"] == 0.0
    assert results[0]["missing_skills"] == ["Python"]
