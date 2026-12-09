import pytest

from src.skill_extractor import extract_skill_evidence


def test_inline_technical_skills_categories_are_explicit_and_distinct() -> None:
    evidence = extract_skill_evidence(
        "TECHNICAL SKILLS\n"
        "- Languages: Java, JavaScript, C++, SQL\n"
        "- Frameworks & Libraries: React.js, Node.js, Express.js\n"
        "- Databases: PostgreSQL, Oracle\n"
        "- Developer Tools: Git, GitHub\n"
        "- Core CS: Data Structures & Algorithms, "
        "Object-Oriented Programming, Database Management Systems, "
        "Computer Networks"
    )

    by_skill = {item["skill"]: item for item in evidence}
    assert {
        "Java",
        "JavaScript",
        "C++",
        "SQL",
        "React",
        "Node.js",
        "Express.js",
        "PostgreSQL",
        "Oracle",
        "Git",
        "GitHub",
        "Data Structures and Algorithms",
        "Object-Oriented Programming",
        "Database Management Systems",
        "Computer Networks",
    }.issubset(by_skill)
    assert "C" not in by_skill
    assert all(item["evidence_source"] == "explicit_skill" for item in evidence)
    assert all(item["evidence_category"] == "explicit_skill" for item in evidence)
    assert by_skill["SQL"]["snippet"] == "- Languages: Java, JavaScript, C++, SQL"
    assert by_skill["PostgreSQL"]["snippet"] == "- Databases: PostgreSQL, Oracle"
    assert by_skill["SQL"]["skill"] != by_skill["PostgreSQL"]["skill"]
    assert by_skill["Computer Networks"]["snippet"].endswith("Computer Networks")


@pytest.mark.parametrize(
    ("heading", "expected_source"),
    [
        ("Technical Expertise:", "explicit_skill"),
        ("Skills:", "explicit_skill"),
        ("Programming Languages:", "explicit_skill"),
        ("Frameworks and Libraries:", "explicit_skill"),
        ("Databases:", "explicit_skill"),
        ("Developer Tools:", "explicit_skill"),
        ("Core CS:", "explicit_skill"),
        ("Projects:", "project_mentioned"),
        ("Work Experience:", "experience_mentioned"),
        ("Professional Experience:", "experience_mentioned"),
        ("Internships:", "experience_mentioned"),
        ("Education:", "education_or_certification"),
        ("Certifications:", "education_or_certification"),
        ("Achievements:", "unclassified_mention"),
        ("Leadership Experience:", "unclassified_mention"),
    ],
)
def test_heading_variants_assign_evidence_source(
    heading: str,
    expected_source: str,
) -> None:
    evidence = extract_skill_evidence(f"{heading}\nPython")

    assert evidence[0]["skill"] == "Python"
    assert evidence[0]["evidence_source"] == expected_source


def test_lowercase_and_colon_headings_and_section_boundaries() -> None:
    evidence = extract_skill_evidence(
        "technical skills:\nPython\n"
        "projects:\n- Built a Python service using SQL.\n"
        "work experience:\nUsed Docker in production."
    )
    by_skill_and_source = {
        (item["skill"], item["evidence_source"]) for item in evidence
    }

    assert ("Python", "explicit_skill") in by_skill_and_source
    assert ("Python", "project_mentioned") in by_skill_and_source
    assert ("SQL", "project_mentioned") in by_skill_and_source
    assert ("Docker", "experience_mentioned") in by_skill_and_source
    assert ("Docker", "explicit_skill") not in by_skill_and_source


def test_same_skill_retains_multiple_evidence_sources_and_small_snippets() -> None:
    evidence = extract_skill_evidence(
        "Technical Skills:\n- Python\n"
        "Projects:\n"
        "- Built a Python API.\n"
        "Unrelated sentence without relevant technology."
    )
    python_items = [item for item in evidence if item["skill"] == "Python"]

    assert [item["evidence_source"] for item in python_items] == [
        "explicit_skill",
        "project_mentioned",
    ]
    assert python_items[0]["snippet"] == "- Python"
    assert python_items[1]["snippet"] == "- Built a Python API."


def test_mentions_outside_recognized_sections_remain_unclassified() -> None:
    evidence = extract_skill_evidence("Python was used in a personal context.")

    assert evidence[0]["evidence_source"] == "unclassified_mention"
    assert evidence[0]["evidence_category"] == "unclassified_mention"


def test_education_category_is_available_without_breaking_legacy_source() -> None:
    evidence = extract_skill_evidence("Education:\nPython coursework.")

    assert evidence[0]["evidence_source"] == "education_or_certification"
    assert evidence[0]["evidence_category"] == "education_mentioned"


def test_javascript_alias_does_not_match_js_suffix_in_framework_names() -> None:
    evidence = extract_skill_evidence(
        "Technical Skills:\nFrameworks and Libraries: React.js, Node.js, Express.js"
    )

    assert "JavaScript" not in {item["skill"] for item in evidence}
