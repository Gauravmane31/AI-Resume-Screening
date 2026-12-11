from __future__ import annotations

import hashlib
from collections.abc import Mapping
from io import BytesIO
from typing import TypedDict

from src.resume_parser import extract_resume_text


class BatchFileResult(TypedDict):
    filename: str
    text: str
    status: str
    message: str


def process_resume_batch(
    files: Mapping[str, bytes],
    *,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[dict[str, str], list[BatchFileResult]]:
    """Extract a batch once per file content and preserve individual errors."""
    if not isinstance(files, Mapping):
        raise TypeError("Files must map filenames to bytes.")
    if isinstance(max_file_bytes, bool) or max_file_bytes <= 0:
        raise ValueError("Maximum file size must be a positive integer.")

    resume_texts: dict[str, str] = {}
    file_results: list[BatchFileResult] = []
    seen_content: dict[str, str] = {}
    filename_counts: dict[str, int] = {}

    for original_name, payload in files.items():
        if not isinstance(original_name, str) or not original_name.strip():
            file_results.append(
                {
                    "filename": str(original_name),
                    "text": "",
                    "status": "error",
                    "message": "Invalid filename.",
                }
            )
            continue
        if not isinstance(payload, bytes):
            file_results.append(
                {
                    "filename": original_name,
                    "text": "",
                    "status": "error",
                    "message": "Invalid PDF data.",
                }
            )
            continue
        if len(payload) > max_file_bytes:
            file_results.append(
                {
                    "filename": original_name,
                    "text": "",
                    "status": "error",
                    "message": "PDF exceeds the configured file-size limit.",
                }
            )
            continue
        if not payload.startswith(b"%PDF"):
            file_results.append(
                {
                    "filename": original_name,
                    "text": "",
                    "status": "error",
                    "message": "File is not a readable PDF.",
                }
            )
            continue

        digest = hashlib.sha256(payload).hexdigest()
        if digest in seen_content:
            file_results.append(
                {
                    "filename": original_name,
                    "text": "",
                    "status": "duplicate",
                    "message": f"Duplicate of {seen_content[digest]}.",
                }
            )
            continue

        extracted = extract_resume_text(BytesIO(payload))
        if not extracted:
            file_results.append(
                {
                    "filename": original_name,
                    "text": "",
                    "status": "error",
                    "message": "No readable text found in PDF.",
                }
            )
            continue

        seen_content[digest] = original_name
        filename_counts[original_name] = filename_counts.get(original_name, 0) + 1
        suffix = filename_counts[original_name]
        candidate_name = original_name if suffix == 1 else f"{original_name} ({suffix})"
        resume_texts[candidate_name] = extracted
        file_results.append(
            {
                "filename": candidate_name,
                "text": extracted,
                "status": "processed",
                "message": "Processed successfully.",
            }
        )

    return resume_texts, file_results
