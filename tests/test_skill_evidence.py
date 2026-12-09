from src.skill_extractor import extract_skill_evidence, extract_skills


def test_category_dictionary_contains_requested_skills() -> None:
    skills = set(extract_skills(" ".join(
        [
            "Python Java JavaScript C C++ C# PHP Go Kotlin TypeScript",
            "HTML CSS React Node.js Express.js Django Flask FastAPI",
            "SQL MySQL PostgreSQL Oracle MongoDB SQLite Redis",
            "Machine Learning Deep Learning Natural Language Processing",
            "Computer Vision TensorFlow PyTorch Scikit-learn Pandas NumPy",
            "Matplotlib Seaborn Git GitHub Linux Docker AWS Azure Google Cloud",
            "Data Structures and Algorithms Object-Oriented Programming",
            "Database Management Systems Computer Networks Operating Systems",
        ]
    )))

    assert {
        "Python",
        "C",
        "C++",
        "C#",
        "FastAPI",
        "PostgreSQL",
        "Natural Language Processing",
        "Computer Vision",
        "Google Cloud",
        "Operating Systems",
    }.issubset(skills)


def test_common_aliases_return_canonical_skills_once() -> None:
    skills = extract_skills(
        "Skills:\nsklearn, scikit learn, js, node, nodejs, ml, dl, nlp, "
        "cv, cpp, postgres, Go"
    )

    assert skills == [
        "C++",
        "JavaScript",
        "Go",
        "Node.js",
        "PostgreSQL",
        "Machine Learning",
        "Deep Learning",
        "Natural Language Processing",
        "Computer Vision",
        "Scikit-learn",
    ]


def test_language_boundaries_avoid_java_and_c_family_false_matches() -> None:
    assert extract_skills("JavaScript") == ["JavaScript"]
    assert extract_skills("C++") == ["C++"]
    assert extract_skills("C#") == ["C#"]
    assert extract_skills("C") == ["C"]
    assert extract_skills("c is a required programming language") == ["C"]
    assert set(extract_skills("Skills:\nc, C++")) == {"C", "C++"}


def test_case_insensitive_matching_and_related_tools_are_not_inferred() -> None:
    skills = extract_skills(
        "PYTHON, PostgreSQL, SQLAlchemy, NoSQL, TensorFlow, "
        "React Native, Gemini AI"
    )

    assert "Python" in skills
    assert "PostgreSQL" in skills
    assert "SQL" not in skills
    assert "Machine Learning" not in skills
    assert "Deep Learning" not in skills
    assert "JavaScript" not in skills
    assert "React" not in skills


def test_ambiguous_aliases_need_skill_context() -> None:
    assert "Computer Vision" not in extract_skills("My CV is attached.")
    assert "Node.js" not in extract_skills("Each graph node is visited.")
    assert "Go" not in extract_skills("We go to school.")
    assert "Computer Vision" in extract_skills("Skills: cv")
    assert "Node.js" in extract_skills("Skills: node")
    assert "Go" in extract_skills("Programming Languages: go")
    assert "Node.js" in extract_skills("node")


def test_explicit_and_project_mentions_have_distinct_sources() -> None:
    evidence = extract_skill_evidence(
        "Technical Skills:\nPython\nProjects:\n"
        "A service that executes Python snippets."
    )

    python_evidence = [item for item in evidence if item["skill"] == "Python"]
    assert [item["evidence_source"] for item in python_evidence] == [
        "explicit_skill",
        "project_mentioned",
    ]
    assert python_evidence[0]["section"] == "Technical Skills"
    assert python_evidence[0]["confidence"] > python_evidence[1]["confidence"]


def test_experience_education_and_evidence_snippets_are_captured() -> None:
    evidence = extract_skill_evidence(
        "Work Experience:\nUsed SQL to prepare reports.\n"
        "Education:\nCompleted Python coursework."
    )

    sql_evidence = next(item for item in evidence if item["skill"] == "SQL")
    python_evidence = next(item for item in evidence if item["skill"] == "Python")
    assert sql_evidence["evidence_source"] == "experience_mentioned"
    assert "SQL" in sql_evidence["snippet"]
    assert python_evidence["evidence_source"] == "education_or_certification"


def test_reference_section_is_not_used_as_skill_evidence() -> None:
    evidence = extract_skill_evidence(
        "Technical Skills:\nSQL\nReferences:\nPython — Jane Smith"
    )

    assert [item["skill"] for item in evidence] == ["SQL"]


def test_contact_details_are_redacted_from_evidence_snippets() -> None:
    evidence = extract_skill_evidence(
        "Technical Skills: Python · person@example.com · +1 555 123 4567"
    )

    snippet = evidence[0]["snippet"]
    assert "person@example.com" not in snippet
    assert "555 123 4567" not in snippet
