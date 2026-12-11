
import logging
import re
import hashlib
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pdfplumber

logger = logging.getLogger(__name__)
_KEEP_HYPHENATED_LINE_WORDS = {
    "back-end",
    "cross-functional",
    "deep-learning",
    "front-end",
    "full-stack",
    "machine-learning",
    "object-oriented",
    "real-time",
    "scikit-learn",
    "ats-oriented",
}


def normalize_resume_text(text: str) -> str:
    """Normalize PDF layout artifacts while retaining section and bullet lines."""
    if not isinstance(text, str):
        raise TypeError("Resume text must be a string.")

    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u00a0", " ")
        .replace("\u00ad", "")
        .replace("\ufeff", "")
    )

    def normalize_hyphenated_break(match: re.Match[str]) -> str:
        left, right = match.groups()
        joined_word = f"{left}-{right}"
        if joined_word.casefold() in _KEEP_HYPHENATED_LINE_WORDS:
            return joined_word
        return left + right

    text = re.sub(
        r"([^\W\d_]+)-[ \t]*\n[ \t]*([^\W\d_]+)",
        normalize_hyphenated_break,
        text,
    )
    text = re.sub(r"(?m)^[ \t]*[•▪●◦‣∙·◆]\s*", "- ", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized_lines = []
    previous_line_was_blank = False
    for line in lines:
        if not line:
            if normalized_lines and not previous_line_was_blank:
                normalized_lines.append("")
            previous_line_was_blank = True
            continue
        normalized_lines.append(line)
        previous_line_was_blank = False

    return "\n".join(normalized_lines).strip()


def extract_resume_text(pdf_path: str | Path | BinaryIO) -> str:
    """Extract text from every page of a PDF path or open binary file."""
    if hasattr(pdf_path, "read"):
        try:
            current_position = pdf_path.tell()
            pdf_path.seek(0)
            pdf_bytes = pdf_path.read()
            pdf_path.seek(current_position)
        except (AttributeError, OSError, TypeError, ValueError):
            pdf_bytes = None
        if pdf_bytes:
            digest = hashlib.sha256(pdf_bytes).hexdigest()
            cached = _extract_bytes_cached(digest, pdf_bytes)
            if cached:
                return cached

    try:
        with pdfplumber.open(pdf_path) as pdf:
            page_texts = [
                page_text
                for page in pdf.pages
                if (page_text := page.extract_text(x_tolerance=1))
            ]
        return normalize_resume_text("\n".join(page_texts))
    except Exception:
        logger.exception("Could not read resume PDF")
        return ""


@lru_cache(maxsize=8)
def _extract_bytes_cached(digest: str, pdf_bytes: bytes) -> str:
    """Cache at most 8 unchanged PDF extractions for the lifetime of the process."""
    del digest
    try:
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            page_texts = [
                page_text
                for page in pdf.pages
                if (page_text := page.extract_text(x_tolerance=1))
            ]
        return normalize_resume_text("\n".join(page_texts))
    except Exception:
        logger.exception("Could not read resume PDF")
        return ""


def clear_resume_extraction_cache() -> None:
    """Clear process-local resume text cache."""
    _extract_bytes_cached.cache_clear()
