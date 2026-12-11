from io import BytesIO

from src.resume_parser import (
    clear_resume_extraction_cache,
    extract_resume_text,
    normalize_resume_text,
)
from src.skill_extractor import extract_skill_evidence


def _make_pdf(
    page_texts: list[str],
    content_streams: list[bytes] | None = None,
) -> BytesIO:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 7 0 R >>"
        ),
    ]

    for index, page_text in enumerate(page_texts):
        content = (
            content_streams[index]
            if content_streams is not None
            else f"BT /F1 12 Tf 20 60 Td ({page_text}) Tj ET".encode()
        )
        objects.append(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode())
        pdf.extend(body + b"\nendobj\n")

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    return BytesIO(pdf)


def test_extract_resume_text_from_every_page() -> None:
    pdf_file = _make_pdf(["First page text", "Second page text"])

    assert extract_resume_text(pdf_file) == "First page text\nSecond page text"


def test_invalid_pdf_returns_empty_text(caplog) -> None:
    assert extract_resume_text(BytesIO(b"not a valid PDF")) == ""
    assert "Could not read resume PDF" in caplog.text


def test_empty_pdf_pages_return_empty_text() -> None:
    assert extract_resume_text(_make_pdf(["", ""])) == ""


def test_normalize_pdf_text_preserves_sections_and_bullets() -> None:
    text = (
        " TECHNICAL SKILLS \r\n\r\n"
        " • Languages: Java, Java-\r\nScript, C++  \r\n"
        "   • Frameworks & Libraries: React.js\u00a0, Node.js"
    )

    assert normalize_resume_text(text) == (
        "TECHNICAL SKILLS\n\n"
        "- Languages: Java, JavaScript, C++\n"
        "- Frameworks & Libraries: React.js , Node.js"
    )


def test_normalize_pdf_text_preserves_meaningful_hyphens() -> None:
    assert normalize_resume_text("Object-\nOriented programming") == (
        "Object-Oriented programming"
    )
    assert normalize_resume_text("ATS-\noriented feedback") == (
        "ATS-oriented feedback"
    )


def test_extract_resume_text_separates_tightly_positioned_words() -> None:
    content = (
        b"BT /F1 12 Tf 20 60 Td "
        b"[(Projects: execution of) -100 "
        b"(Java, JavaScript, Python, C++)] TJ ET"
    )
    pdf_file = _make_pdf(["", ""], [content, b""])

    extracted_text = extract_resume_text(pdf_file)
    assert extracted_text == "Projects: execution of Java, JavaScript, Python, C++"
    project_skills = {
        item["skill"]
        for item in extract_skill_evidence(extracted_text)
        if item["evidence_category"] == "project_mentioned"
    }
    assert {"Java", "JavaScript", "Python", "C++"} <= project_skills


def test_extraction_cache_can_be_cleared_and_returns_same_text() -> None:
    clear_resume_extraction_cache()
    pdf_file = _make_pdf(["Cached PDF text"])

    first = extract_resume_text(pdf_file)
    pdf_file.seek(0)
    second = extract_resume_text(pdf_file)

    assert first == second == "Cached PDF text"
    clear_resume_extraction_cache()
