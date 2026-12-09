import re

_TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+(?:\.[a-z0-9]+|-[a-z0-9]+|[+#]+)*|[+#]",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_URL_PATTERN = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_PERSONAL_FIELD_PATTERN = re.compile(
    r"^\s*(?:candidate\s+name|name|email|e-mail|phone|mobile|address|"
    r"date\s+of\s+birth|dob|age|gender|sex|pronouns|religion|caste|"
    r"ethnicity|race|nationality|marital\s+status|disability|photo(?:graph)?)"
    r"\s*[:\-]",
    re.IGNORECASE,
)
_PROTECTED_ATTRIBUTE_PATTERN = re.compile(
    r"\b(?:age|gender|sex|religion|caste|ethnicity|race|nationality|"
    r"marital\s+status|disability|pronouns|male|female|nonbinary|"
    r"non-binary|transgender)\b",
    re.IGNORECASE,
)
_NAME_WORD_PATTERN = re.compile(r"^[^\W\d_]+(?:['’-][^\W\d_]+)*$")
_REFERENCES_HEADER_PATTERN = re.compile(
    r"^\s*(?:references|referees|personal references)(?:\s*:.*)?$",
    re.IGNORECASE,
)
_JOB_TITLE_WORDS = {
    "analyst",
    "architect",
    "consultant",
    "developer",
    "engineer",
    "intern",
    "manager",
    "scientist",
    "student",
}
_NON_NAME_HEADING_WORDS = {
    "achievements",
    "awards",
    "certifications",
    "contact",
    "databases",
    "education",
    "employment",
    "experience",
    "frameworks",
    "interests",
    "languages",
    "objective",
    "profile",
    "projects",
    "publications",
    "professional",
    "programming",
    "skills",
    "summary",
    "technical",
    "tools",
    "volunteer",
    "work",
}


def sanitize_text_for_matching(text: str, *, is_resume: bool = False) -> str:
    """Remove personal/contact data and protected-attribute text before scoring."""
    if not isinstance(text, str):
        raise TypeError("Text to sanitize must be a string.")

    sanitized_lines = []
    first_content_line = True
    for line in text.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        if is_resume and _REFERENCES_HEADER_PATTERN.match(stripped_line):
            break
        if _PERSONAL_FIELD_PATTERN.match(stripped_line):
            continue
        if _PROTECTED_ATTRIBUTE_PATTERN.search(stripped_line):
            continue

        if is_resume and first_content_line:
            possible_name = re.split(r"\s+[|•]\s+", stripped_line, maxsplit=1)[0]
            name_words = possible_name.split()
            if (
                2 <= len(name_words) <= 3
                and all(
                    _NAME_WORD_PATTERN.fullmatch(word)
                    and (word.istitle() or word.isupper())
                    for word in name_words
                )
                and not any(word.casefold() in _JOB_TITLE_WORDS for word in name_words)
                and not any(
                    word.casefold() in _NON_NAME_HEADING_WORDS
                    for word in name_words
                )
            ):
                line_parts = re.split(r"\s+[|•]\s+", stripped_line, maxsplit=1)
                if len(line_parts) == 1:
                    first_content_line = False
                    continue
                line = line_parts[1].strip()
                if not line:
                    first_content_line = False
                    continue
        first_content_line = False

        cleaned_line = _EMAIL_PATTERN.sub(" ", line)
        cleaned_line = _PHONE_PATTERN.sub(" ", cleaned_line)
        cleaned_line = _URL_PATTERN.sub(" ", cleaned_line)
        if cleaned_line.strip():
            sanitized_lines.append(cleaned_line)

    return "\n".join(sanitized_lines)


def preprocess_text(text: str) -> str:
    """Lowercase and tokenize text while preserving technical terms and negation."""
    if not isinstance(text, str):
        raise TypeError("Text to preprocess must be a string.")

    tokens = _TOKEN_PATTERN.findall(text.lower())
    return " ".join(tokens)