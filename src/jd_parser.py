import re
from functools import lru_cache
from typing import TypedDict

from src.skill_extractor import (
    SKILL_ALIASES,
    extract_skills,
    find_skill_mentions,
)
from src.preprocessor import sanitize_text_for_matching

_REQUIRED_LANGUAGE = re.compile(
    r"\b(?:required|mandatory|essential|must(?:[-\s]+have)?|minimum)\b",
    re.IGNORECASE,
)
_PREFERRED_LANGUAGE = re.compile(
    r"\b(?:preferred|nice[-\s]+to[-\s]+have|bonus|ideally|a\s+plus)\b",
    re.IGNORECASE,
)
_NEGATED_REQUIREMENT = re.compile(
    r"\b(?:not\s+required|not\s+mandatory|optional)\b",
    re.IGNORECASE,
)
_YEARS_REQUIREMENT = re.compile(
    r"\b(?:at\s+least\s+|minimum\s+(?:of\s+)?)?\d+\+?\s+years?"
    r"(?:\s+of\s+(?:relevant\s+)?experience)?\b",
    re.IGNORECASE,
)
_EXPERIENCE_WORDING = re.compile(
    r"\b(?:experience|experienced|proficiency|proficient)\b",
    re.IGNORECASE,
)
_EDUCATION_REQUIREMENT = re.compile(
    r"\b(?:bachelor'?s?|master'?s?|associate'?s?|ph\.?\s*d\.?|doctorate)"
    r"(?:\s+degree)?\b|\bdegree\s+in\b",
    re.IGNORECASE,
)
_REQUIRED_HEADINGS = {
    "required",
    "required skills",
    "required qualifications",
    "mandatory skills",
    "must have",
    "must have skills",
    "minimum qualifications",
    "requirements",
    "required requirements",
}
_PREFERRED_HEADINGS = {
    "preferred",
    "preferred skills",
    "preferred qualifications",
    "nice to have",
    "nice to have skills",
    "bonus skills",
}
_OTHER_HEADINGS = {
    "skills",
    "technical skills",
    "qualifications",
    "responsibilities",
    "experience",
    "education",
    "about the role",
    "role overview",
    "what you will do",
    "what you ll do",
    "what you will bring",
    "what you ll bring",
    "benefits",
}


class JobDescriptionAnalysis(TypedDict):
    cleaned_text: str
    mentioned_skills: list[str]
    required_skills: list[str]
    preferred_skills: list[str]
    unclassified_skills: list[str]
    experience_requirements: list[str]
    education_requirements: list[str]


def extract_jd_text(jd_text: str) -> str:
    """Validate a job description and normalize its whitespace."""
    if not isinstance(jd_text, str):
        raise TypeError("Job description must be a string.")

    cleaned_text = re.sub(r"\s+", " ", jd_text).strip()
    if not cleaned_text:
        raise ValueError("Job description cannot be empty.")

    return cleaned_text


def _normalize_heading(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _heading_context(line: str) -> tuple[bool, str | None, str]:
    """Return whether a line is a recognized heading and its inline content."""
    header = line.strip()
    content = ""
    if ":" in header:
        header, content = header.split(":", maxsplit=1)
        content = content.strip()
    normalized = _normalize_heading(header)

    if normalized in _REQUIRED_HEADINGS:
        return True, "required", content
    if normalized in _PREFERRED_HEADINGS:
        return True, "preferred", content
    if normalized in _OTHER_HEADINGS:
        return True, None, content
    return False, None, line


def _context_for_skill(
    text: str,
    skill: str,
    inherited_context: str | None,
) -> str | None:
    mentions = [
        (start, end)
        for mentioned_skill, start, end in find_skill_mentions(text)
        if mentioned_skill == skill
    ]
    if not mentions:
        return inherited_context

    markers: list[tuple[int, int, str | None]] = []
    negated_matches = list(_NEGATED_REQUIREMENT.finditer(text))
    for match in negated_matches:
        markers.append((match.start(), match.end(), None))

    for match in _PREFERRED_LANGUAGE.finditer(text):
        markers.append((match.start(), match.end(), "preferred"))
    for match in _REQUIRED_LANGUAGE.finditer(text):
        if any(
            negated.start() <= match.start() < negated.end()
            for negated in negated_matches
        ):
            continue
        markers.append((match.start(), match.end(), "required"))

    if not markers:
        return inherited_context

    distinct_contexts = {context for _, _, context in markers}
    if len(distinct_contexts) == 1:
        return next(iter(distinct_contexts))

    start, end = mentions[0]
    center = (start + end) / 2
    _, _, nearest_context = min(
        markers,
        key=lambda marker: abs((marker[0] + marker[1]) / 2 - center),
    )
    return nearest_context


def _is_bare_skill_list(text: str, skills: list[str]) -> bool:
    remainder = text.casefold()
    for aliases in SKILL_ALIASES.values():
        for alias in aliases:
            parts = re.escape(alias).split(r"\ ")
            alias_pattern = r"\s+".join(parts)
            remainder = re.sub(
                rf"(?<![\w+#]){alias_pattern}(?![\w+#])",
                " ",
                remainder,
                flags=re.IGNORECASE,
            )
    remainder = re.sub(r"[\W_]+", "", remainder)
    return bool(skills) and not remainder


@lru_cache(maxsize=64)
def analyze_job_description(jd_text: str) -> JobDescriptionAnalysis:
    """Extract skills and explicitly stated requirement context from a JD.

    Skills that lack required/preferred wording remain unclassified, except for
    a JD made up only of a bare skill list, which preserves the v1.0 API behavior.
    """
    extract_jd_text(jd_text)
    jd_text = sanitize_text_for_matching(jd_text)
    cleaned_text = extract_jd_text(jd_text)
    mentioned_skills = extract_skills(cleaned_text)
    required: set[str] = set()
    preferred: set[str] = set()
    experience_requirements: list[str] = []
    education_requirements: list[str] = []
    current_context: str | None = None

    for raw_line in re.split(r"[\r\n]+", jd_text):
        line = raw_line.strip()
        if not line:
            continue

        is_heading, heading_context, inline_content = _heading_context(line)
        if is_heading:
            current_context = heading_context
            line = inline_content
        if not line:
            continue

        if _YEARS_REQUIREMENT.search(line) and _EXPERIENCE_WORDING.search(line):
            experience_requirements.append(line)
        if _EDUCATION_REQUIREMENT.search(line):
            education_requirements.append(line)

        clauses = re.split(r"[;]+|(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])", line)
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            clause_is_heading, clause_context, clause_content = _heading_context(clause)
            if clause_is_heading:
                current_context = clause_context
                clause = clause_content
            skills = extract_skills(clause)
            for skill in skills:
                context = _context_for_skill(clause, skill, current_context)
                if context == "required":
                    required.add(skill)
                elif context == "preferred":
                    preferred.add(skill)

    preferred.difference_update(required)
    if not required and not preferred and _is_bare_skill_list(
        cleaned_text, mentioned_skills
    ):
        required.update(mentioned_skills)

    unclassified = set(mentioned_skills) - required - preferred
    return {
        "cleaned_text": cleaned_text,
        "mentioned_skills": mentioned_skills,
        "required_skills": [
            skill for skill in mentioned_skills if skill in required
        ],
        "preferred_skills": [
            skill for skill in mentioned_skills if skill in preferred
        ],
        "unclassified_skills": [
            skill for skill in mentioned_skills if skill in unclassified
        ],
        "experience_requirements": list(dict.fromkeys(experience_requirements)),
        "education_requirements": list(dict.fromkeys(education_requirements)),
    }