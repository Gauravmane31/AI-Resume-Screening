from src.jd_parser import analyze_job_description


def test_required_and_preferred_skills_are_classified_separately() -> None:
    analysis = analyze_job_description(
        "Required Skills:\nPython, SQL\nPreferred Skills:\nAWS, Docker"
    )

    assert analysis["required_skills"] == ["Python", "SQL"]
    assert set(analysis["preferred_skills"]) == {"AWS", "Docker"}
    assert analysis["unclassified_skills"] == []


def test_required_and_preferred_cues_can_share_a_sentence() -> None:
    analysis = analyze_job_description(
        "Python is required, while AWS is preferred."
    )

    assert analysis["required_skills"] == ["Python"]
    assert analysis["preferred_skills"] == ["AWS"]


def test_unclassified_mentions_are_not_assumed_to_be_requirements() -> None:
    analysis = analyze_job_description(
        "Our current platform uses Python and PostgreSQL."
    )

    assert analysis["required_skills"] == []
    assert analysis["preferred_skills"] == []
    assert analysis["unclassified_skills"] == ["Python", "PostgreSQL"]


def test_job_title_text_does_not_get_removed_as_a_resume_name() -> None:
    analysis = analyze_job_description("Senior Python")

    assert analysis["mentioned_skills"] == ["Python"]
    assert analysis["unclassified_skills"] == ["Python"]


def test_bare_skill_list_keeps_v10_matching_compatibility() -> None:
    analysis = analyze_job_description("Python, JavaScript")

    assert analysis["required_skills"] == ["Python", "JavaScript"]


def test_negated_requirement_is_not_marked_required() -> None:
    analysis = analyze_job_description(
        "Required Skills:\nPython is not required."
    )

    assert analysis["required_skills"] == []
    assert analysis["unclassified_skills"] == ["Python"]


def test_explicit_experience_and_education_requirements_are_extracted() -> None:
    analysis = analyze_job_description(
        "Minimum 3 years of professional experience.\n"
        "Bachelor's degree in Computer Science required."
    )

    assert analysis["experience_requirements"] == [
        "Minimum 3 years of professional experience."
    ]
    assert analysis["education_requirements"] == [
        "Bachelor's degree in Computer Science required."
    ]
