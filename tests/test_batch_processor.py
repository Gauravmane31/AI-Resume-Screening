from io import BytesIO

from src.batch_processor import process_resume_batch


def _make_pdf(page_text: str) -> bytes:
    content = f"BT /F1 12 Tf 20 60 Td ({page_text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content + b"\nendstream",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n"
        ).encode()
    )
    return bytes(pdf)


def test_batch_skips_invalid_and_duplicate_files() -> None:
    valid = _make_pdf("Python developer")
    resumes, statuses = process_resume_batch(
        {
            "valid.pdf": valid,
            "copy.pdf": valid,
            "invalid.pdf": b"not a pdf",
        }
    )

    assert list(resumes) == ["valid.pdf"]
    assert [item["status"] for item in statuses] == [
        "processed",
        "duplicate",
        "error",
    ]


def test_batch_rejects_oversized_pdf() -> None:
    resumes, statuses = process_resume_batch(
        {"large.pdf": b"%PDF" + b"x" * 100},
        max_file_bytes=10,
    )

    assert resumes == {}
    assert statuses[0]["status"] == "error"
    assert "file-size" in statuses[0]["message"]
