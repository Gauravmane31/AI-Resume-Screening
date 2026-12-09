import pytest

from src.matcher import match_resumes


def test_required_preferred_and_missing_skills_are_reported() -> None:
    result = match_resumes(
        "Required Skills: Python, SQL\nPreferred Skills: AWS",
        {
            "candidate.pdf": (
                "Technical Skills:\nPython\nProjects:\n"
                "A cloud project using AWS."
            )
        },
    )[0]

    assert result["matching_required_skills"] == ["Python"]
    assert result["matching_preferred_skills"] == ["AWS"]
    assert result["missing_required_skills"] == ["SQL"]
    assert result["missing_preferred_skills"] == []
    assert result["missing_skills"] == ["SQL"]
    assert result["skill_match_score"] == pytest.approx(2 / 3 * 100)


def test_project_evidence_is_separate_and_supports_the_matching_skill() -> None:
    result = match_resumes(
        "Python",
        {"portfolio.pdf": "Projects:\nA Python automation tool."},
    )[0]

    assert result["project_mentioned_skills"] == ["Python"]
    assert result["explicit_skills"] == []
    assert result["supporting_evidence_snippets"][0]["evidence_source"] == (
        "project_mentioned"
    )
    assert "not proof of proficiency" in result["score_explanation"]


def test_aliases_do_not_award_duplicate_skill_points() -> None:
    result = match_resumes(
        "Required Skills: JavaScript and JS",
        {"candidate.pdf": "Skills: JS"},
    )[0]

    assert result["matching_skills"] == ["JavaScript"]
    assert result["skill_match_score"] == 100.0


def test_unclassified_jd_skills_do_not_contribute_to_skill_score() -> None:
    result = match_resumes(
        "The team currently uses Python.",
        {"candidate.pdf": "Technical Skills:\nPython"},
    )[0]

    assert result["matching_skills"] == ["Python"]
    assert result["skill_match_score"] == 0.0
    assert "0 of 0" in result["score_explanation"]


def test_ties_have_deterministic_filename_order_and_scores_are_bounded() -> None:
    results = match_resumes(
        "Required Skills: Python",
        {"zeta.pdf": "Python", "alpha.pdf": "Python"},
    )

    assert [result["candidate_filename"] for result in results] == [
        "alpha.pdf",
        "zeta.pdf",
    ]
    assert all(0.0 <= result["overall_match_score"] <= 100.0 for result in results)


def test_names_and_protected_fields_do_not_change_candidate_scores() -> None:
    results = match_resumes(
        "Required Skills: Python\nExperience: software engineer",
        {
            "first.pdf": (
                "John Doe\nGender: female\nAge: 29\n"
                "Technical Skills:\nPython\nExperience:\nSoftware engineer."
            ),
            "second.pdf": (
                "Jane Roe\nGender: male\nAge: 61\n"
                "Technical Skills:\nPython\nExperience:\nSoftware engineer."
            ),
        },
    )

    assert results[0]["overall_match_score"] == results[1]["overall_match_score"]
    assert results[0]["tfidf_score"] == results[1]["tfidf_score"]
    assert results[0]["skill_match_score"] == results[1]["skill_match_score"]
