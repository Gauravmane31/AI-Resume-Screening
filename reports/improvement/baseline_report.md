# Baseline Improvement Report

## Environment

- Date: 2026-12-11
- OS: Linux 7.3.8-200.fc44.x86_64
- Python: 3.12.16
- NumPy: 2.5.5
- pandas: 3.1.2
- scikit-learn: 1.9.1
- pdfplumber: 0.11.11
- Streamlit: 1.68.0
- pytest: 9.2.0
- Matplotlib: 3.11.2

## Baseline test and evaluation results

Before implementation:

- Tests: 69 passed, 0 failed, 0 skipped.
- Synthetic resumes: 15.
- Synthetic job descriptions: 5.
- Candidate-JD pairs: 75.
- Ground-truth skill labels: 96.
- Micro precision: 1.000.
- Micro recall: 1.000.
- Micro F1: 1.000.
- Macro precision: 1.000.
- Macro recall: 1.000.
- Macro F1: 1.000.
- MRR: 1.000.
- NDCG@5: 0.945673210494823.
- Precision@5: 0.9199999999999999.

These results are measurements on the included synthetic corpus only and are
not evidence of real-world recruiting accuracy.

## Baseline architecture

The original application was a single `app.py` Streamlit page. It used
`resume_parser.py`, `preprocessor.py`, `skill_extractor.py`, `jd_parser.py`,
`matcher.py`, and `evaluator.py`. PDF extraction occurred on every rerun or
batch entry. Matching fitted a TF-IDF vectorizer separately for each
`match_resumes()` call. The UI exposed upload, ranking, candidate expansion,
and a synthetic benchmark panel but had no persistent in-session dashboard,
comparison view, theme selector, CSV export, or batch-level duplicate handling.

## Baseline performance methodology

Measurements used the repository virtual environment and
`data/resumes/Gaurav_Mane_CSE_CV.pdf`. PDF extraction was measured across 10
fresh open-file repetitions. Skill extraction, JD parsing, and matching were
measured on the representative PDF text and a required/preferred JD:
`Required Skills: Python, SQL, AWS; Preferred Skills: Docker, Git`.
Times are wall-clock medians/means as identified in the comparison report.
Memory was sampled with `tracemalloc` after 10 PDF extractions.

Representative baseline measurements:

| Operation | Baseline result |
| --- | --- |
| PDF text extraction (10-sample mean) | 324.364 ms |
| Skill extraction | 28.597 ms; 31 evidence items |
| JD parsing | 2.753 ms; 5 skills |
| Match batch/end-to-end | 31.683 ms; 1 result |
| Traced memory after extraction | 39,261.3 KiB |

Startup behavior was a Streamlit server and health endpoint; no formal
before-change startup benchmark was captured. This report does not claim an
application startup improvement without a controlled before/after measurement.

## Bottlenecks and limitations found

- Repeated PDF extraction had no content-based cache.
- Batch processing did not provide a common duplicate, size, or invalid-file
  policy.
- Resume extraction and matching logged broad exceptions but could not preserve
  per-file status in the UI.
- JD parsing was repeated for unchanged JDs during Streamlit reruns.
- The original UI had limited navigation and no theme system or session
  dashboard.
- The current skill matcher is rule-based and remains a heuristic.
- Existing PDFs and synthetic text vary enough that benchmark timings are
  representative rather than universal.
