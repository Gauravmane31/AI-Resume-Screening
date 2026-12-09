import re
from typing import Literal, TypedDict

from src.preprocessor import sanitize_text_for_matching

EvidenceSource = Literal[
    "explicit_skill",
    "project_mentioned",
    "experience_mentioned",
    "education_or_certification",
    "unclassified_mention",
]
EvidenceCategory = Literal[
    "explicit_skill",
    "project_mentioned",
    "experience_mentioned",
    "education_mentioned",
    "unclassified_mention",
]

SKILLS_BY_CATEGORY: dict[str, dict[str, tuple[str, ...]]] = {
    "Programming Languages": {
        "Python": ("python",),
        "Java": ("java",),
        "C++": ("c++", "cpp", "c plus plus"),
        "C#": ("c#", "c sharp"),
        "JavaScript": ("javascript", "js"),
        "C": ("c",),
        "PHP": ("php",),
        "Go": ("go", "golang"),
        "Kotlin": ("kotlin",),
        "TypeScript": ("typescript", "type script"),
    },
    "Web Development": {
        "HTML": ("html",),
        "CSS": ("css",),
        "React": ("react", "react.js"),
        "Node.js": ("node.js", "nodejs", "node"),
        "Express.js": ("express.js", "express js", "express"),
        "Django": ("django",),
        "Flask": ("flask",),
        "FastAPI": ("fastapi", "fast api"),
    },
    "Databases": {
        "SQL": ("sql",),
        "MySQL": ("mysql",),
        "PostgreSQL": ("postgresql", "postgres"),
        "Oracle": ("oracle",),
        "MongoDB": ("mongodb",),
        "SQLite": ("sqlite",),
        "Redis": ("redis",),
    },
    "Data Science and Machine Learning": {
        "Machine Learning": ("machine learning", "machine-learning", "ml"),
        "Deep Learning": ("deep learning", "dl"),
        "Natural Language Processing": (
            "natural language processing",
            "nlp",
        ),
        "Computer Vision": ("computer vision", "cv"),
        "TensorFlow": ("tensorflow",),
        "PyTorch": ("pytorch",),
        "Scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
        "Pandas": ("pandas",),
        "NumPy": ("numpy",),
        "Matplotlib": ("matplotlib",),
        "Seaborn": ("seaborn",),
    },
    "Tools and Platforms": {
        "Git": ("git",),
        "GitHub": ("github",),
        "Linux": ("linux",),
        "Docker": ("docker",),
        "AWS": ("aws", "amazon web services"),
        "Azure": ("azure",),
        "Google Cloud": ("google cloud", "gcp"),
    },
    "Core Computer Science": {
        "Data Structures and Algorithms": (
            "data structures and algorithms",
            "data structures & algorithms",
            "dsa",
        ),
        "Object-Oriented Programming": (
            "object-oriented programming",
            "object oriented programming",
            "oop",
        ),
        "Database Management Systems": (
            "database management systems",
            "database management system",
            "dbms",
        ),
        "Computer Networks": ("computer networks",),
        "Operating Systems": ("operating systems", "operating system"),
    },
}

SKILL_ALIASES = {
    skill: aliases
    for skills in SKILLS_BY_CATEGORY.values()
    for skill, aliases in skills.items()
}

_SKILL_CATEGORIES = {
    skill: category
    for category, skills in SKILLS_BY_CATEGORY.items()
    for skill in skills
}
_SECTION_SOURCE: dict[str, EvidenceSource] = {
    "explicit_skill": "explicit_skill",
    "project": "project_mentioned",
    "experience": "experience_mentioned",
    "education": "education_or_certification",
    "unclassified": "unclassified_mention",
}
_SECTION_HEADINGS: dict[str, tuple[str, ...]] = {
    "explicit_skill": (
        "technical skills",
        "technical expertise",
        "skills",
        "languages",
        "programming languages",
        "frameworks and libraries",
        "frameworks libraries",
        "frameworks",
        "libraries",
        "databases",
        "developer tools",
        "tools and technologies",
        "technical competencies",
        "core competencies",
        "core cs",
        "core computer science",
        "core concepts",
    ),
    "project": (
        "projects",
        "project",
        "academic projects",
        "personal projects",
        "selected projects",
        "software projects",
    ),
    "experience": (
        "work experience",
        "professional experience",
        "experience",
        "employment history",
        "work history",
        "internships",
        "internship experience",
    ),
    "education": (
        "education",
        "education and certifications",
        "academic background",
        "certifications",
        "certification",
        "certificates",
        "licenses and certifications",
    ),
    "unclassified": (
        "summary",
        "professional summary",
        "objective",
        "career objective",
        "profile",
        "awards",
        "publications",
        "volunteer experience",
        "references",
        "achievements",
        "leadership experience",
        "leadership",
        "leadership experience",
        "additional information",
        "interests",
    ),
}
_CONFIDENCE_BY_SOURCE: dict[EvidenceSource, float] = {
    "explicit_skill": 1.0,
    "project_mentioned": 0.75,
    "experience_mentioned": 0.85,
    "education_or_certification": 0.7,
    "unclassified_mention": 0.4,
}
_EVIDENCE_CATEGORY_BY_SOURCE: dict[EvidenceSource, EvidenceCategory] = {
    "explicit_skill": "explicit_skill",
    "project_mentioned": "project_mentioned",
    "experience_mentioned": "experience_mentioned",
    "education_or_certification": "education_mentioned",
    "unclassified_mention": "unclassified_mention",
}
_BOUNDARY_TEMPLATE = r"(?<![\w+#]){}(?![\w+#])"
_BULLET_PREFIX = re.compile(r"^\s*(?:[-*•·▪●◦‣∙]\s*)+")
_C_LANGUAGE_CONTEXT = re.compile(
    r"\b(?:programming|language|skills?|required|preferred|mandatory|must)\b",
    re.IGNORECASE,
)
_GO_LANGUAGE_CONTEXT = re.compile(
    r"\b(?:programming|language|backend|server|developer|required|preferred)\b",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


class SkillEvidence(TypedDict):
    skill: str
    category: str
    evidence_source: EvidenceSource
    evidence_category: EvidenceCategory
    snippet: str
    section: str
    confidence: float


def _section_header(line: str) -> tuple[str, str, str] | None:
    cleaned_line = line.strip().lstrip("#•*-·▪●◦‣∙ ").strip()
    for section_type, headings in _SECTION_HEADINGS.items():
        for heading in sorted(headings, key=len, reverse=True):
            words = re.findall(r"[a-z0-9]+", heading.casefold())
            separator = r"[\s&./-]+"
            heading_pattern = separator.join(re.escape(word) for word in words)
            match = re.match(
                rf"^{heading_pattern}(?=$|[\s:|—–,;/\-])",
                cleaned_line,
                flags=re.IGNORECASE,
            )
            if match:
                section_name = match.group().strip().rstrip(":—–—|,-").strip()
                return section_type, section_name, line.strip()

    header, separator, _ = cleaned_line.partition(":")
    if separator and 1 <= len(header.split()) <= 5:
        return "unclassified", header.strip(), line.strip()

    return None


def _snippet_for_match(line: str, start: int, end: int) -> str:
    if not _BULLET_PREFIX.match(line):
        line_start = line.rfind("\n", 0, start) + 1
        line_end = line.find("\n", end)
        if line_end == -1:
            line_end = len(line)
        line = line[line_start:line_end]
        start -= line_start
        end -= line_start

    sentence_start = 0
    sentence_end = len(line)
    for boundary in _SENTENCE_BOUNDARY.finditer(line):
        if boundary.end() <= start:
            sentence_start = boundary.end()
        elif boundary.start() >= end:
            sentence_end = boundary.start()
            break

    if sentence_end - sentence_start <= 220:
        snippet = line[sentence_start:sentence_end].strip()
    else:
        left = max(sentence_start, start - 75)
        right = min(sentence_end, end + 75)
        snippet = line[left:right].strip()
        if left > sentence_start:
            snippet = "…" + snippet
        if right < sentence_end:
            snippet += "…"

    snippet = _EMAIL_PATTERN.sub("[contact redacted]", snippet)
    snippet = _PHONE_PATTERN.sub("[contact redacted]", snippet)
    return snippet


def _matches_for_line(
    line: str,
    section_type: str | None,
) -> list[tuple[str, int, int]]:
    mentions: list[tuple[str, int, int]] = []
    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            flags = re.IGNORECASE
            has_c_context = (
                section_type == "explicit_skill"
                or _C_LANGUAGE_CONTEXT.search(line) is not None
            )
            if skill == "C" and not has_c_context:
                flags = 0
                alias = alias.upper()
            if skill == "Go" and alias == "go":
                if section_type != "explicit_skill" and not (
                    _GO_LANGUAGE_CONTEXT.search(line)
                    or line.strip() == "Go"
                ):
                    continue
                flags = 0 if section_type != "explicit_skill" else re.IGNORECASE
                alias = "Go"
            if skill == "Node.js" and alias == "node":
                if section_type != "explicit_skill" and not re.search(
                    r"\b(?:runtime|server|backend|javascript|express)\b",
                    line,
                    flags=re.IGNORECASE,
                ) and line.strip().casefold() != "node":
                    continue
            if skill == "Computer Vision" and alias == "cv":
                if section_type != "explicit_skill":
                    continue
            alias_pattern = r"\s+".join(
                re.escape(word).replace(r"\-", r"[-\s]*")
                for word in alias.split()
            )
            if skill == "JavaScript" and alias == "js":
                pattern = re.compile(r"(?<![\w.+#])js(?![\w+#])", flags=flags)
            else:
                pattern = re.compile(
                    _BOUNDARY_TEMPLATE.format(alias_pattern),
                    flags=flags,
                )
            for match in pattern.finditer(line):
                if skill == "React" and re.match(
                    r"\s+native\b", line[match.end() :], flags=re.IGNORECASE
                ):
                    continue
                mentions.append((skill, match.start(), match.end()))

    return mentions


def _append_block_evidence(
    block: str,
    section_type: str | None,
    section_name: str,
    evidence: list[SkillEvidence],
    seen: set[tuple[str, str, str, str]],
) -> None:
    source: EvidenceSource = (
        _SECTION_SOURCE[section_type]
        if section_type is not None
        else "unclassified_mention"
    )
    for skill, start, end in _matches_for_line(block, section_type):
        snippet = _snippet_for_match(block, start, end)
        key = (skill, source, section_name, snippet)
        if key in seen:
            continue
        seen.add(key)
        evidence.append(
            {
                "skill": skill,
                "category": _SKILL_CATEGORIES[skill],
                "evidence_source": source,
                "evidence_category": _EVIDENCE_CATEGORY_BY_SOURCE[source],
                "snippet": snippet,
                "section": section_name,
                "confidence": _CONFIDENCE_BY_SOURCE[source],
            }
        )


def find_skill_mentions(text: str) -> list[tuple[str, int, int]]:
    """Return canonical skill names and their character positions in one text unit."""
    if not isinstance(text, str):
        raise TypeError("Text to search for skills must be a string.")
    return _matches_for_line(text, section_type=None)


def extract_skill_evidence(
    text: str,
    *,
    is_resume: bool = True,
) -> list[SkillEvidence]:
    """Extract canonical skills with section, source, snippet, and evidence strength."""
    if not isinstance(text, str):
        raise TypeError("Text to search for skills must be a string.")

    text = sanitize_text_for_matching(text, is_resume=is_resume)
    evidence: list[SkillEvidence] = []
    seen: set[tuple[str, str, str, str]] = set()
    section_type: str | None = None
    section_name = "Unspecified"
    block_lines: list[str] = []
    block_section_type: str | None = None
    block_section_name = "Unspecified"

    def flush_block() -> None:
        if block_lines:
            _append_block_evidence(
                "\n".join(line.strip() for line in block_lines),
                block_section_type,
                block_section_name,
                evidence,
                seen,
            )
            block_lines.clear()

    for line in text.splitlines():
        if not line.strip():
            flush_block()
            continue

        header = _section_header(line)
        if header is not None:
            flush_block()
            section_type, section_name, _ = header

        if block_lines and _BULLET_PREFIX.match(line):
            flush_block()
        if not block_lines:
            block_section_type = section_type
            block_section_name = section_name
        block_lines.append(line)

    flush_block()
    return evidence


def extract_skills(text: str) -> list[str]:
    """Return unique canonical skills found as whole terms in the supplied text."""
    present_skills = {
        item["skill"] for item in extract_skill_evidence(text, is_resume=False)
    }
    return [skill for skill in SKILL_ALIASES if skill in present_skills]
