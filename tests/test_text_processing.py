import pytest

from src.jd_parser import extract_jd_text
from src.preprocessor import preprocess_text
from src.skill_extractor import extract_skills


def test_job_description_is_trimmed_and_whitespace_normalized() -> None:
    assert extract_jd_text("  Python\tdeveloper\nneeded  ") == (
        "Python developer needed"
    )


@pytest.mark.parametrize("text", ["", "  \n\t"])
def test_empty_job_description_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        extract_jd_text(text)


def test_preprocessor_preserves_negation_and_technical_terms() -> None:
    assert preprocess_text("NOT proficient in C++, Node.js!  Python.") == (
        "not proficient in c++ node.js python"
    )


def test_extract_skills_is_case_insensitive_and_avoids_partial_matches() -> None:
    assert extract_skills("PYTHON, JavaScript, C++, and NoSQL") == [
        "Python",
        "C++",
        "JavaScript",
    ]


def test_empty_text_has_no_skills() -> None:
    assert extract_skills("") == []
