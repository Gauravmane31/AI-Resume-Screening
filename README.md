# AI Resume Screening System — Version 1.2

A Streamlit decision-support application that compares a job description with
multiple PDF resumes. It extracts resume text, identifies technical skills and
their evidence context, then ranks candidates with TF-IDF similarity and exact
skill overlap.

The score is a heuristic relevance indicator, not a probability of hiring
success or an automatic hiring decision. Human review is required. Names,
contact details, photographs, and protected personal characteristics are not
used to calculate scores.

## Version 1.1 features

- Categorized, configurable skill dictionary with canonical names and aliases.
- Whole-term matching that distinguishes Java from JavaScript, C from C++, SQL
  from PostgreSQL, and exact skills from related technologies.
- Section-aware evidence for skills listed explicitly, mentioned in projects,
  work experience, or education/certifications.
- Case-insensitive section headings, inline skill categories, and common
  heading variants such as Technical Expertise, Core CS, and Developer Tools.
- PDF text cleanup that retains section and bullet boundaries while repairing
  line-wrapped and hyphenated words.
- Evidence snippets with email addresses and phone numbers redacted.
- Candidate name/contact header lines and protected-attribute text are excluded
  from scoring inputs.
- JD analysis that separates explicitly required and preferred skills. Skill
  mentions without requirement context remain unclassified and do not enter the
  skill-match score.
- Candidate details with exact matches, missing requirements, evidence sources,
  and a score explanation.

## Version 1.2 evaluation

Run the evaluation pipeline from the project root:

```bash
.venv/bin/python -m src.evaluator
```

The optional **Synthetic evaluation benchmark** panel in Streamlit runs the
same pipeline. Evaluation metrics are separate from the per-candidate 70/30
match scores.

### Dataset and ground truth

`data/evaluation/` contains 15 synthetic resume text fixtures covering Python,
Java, frontend, backend, data analysis, machine learning, full-stack, database,
mixed-skill, and limited-skill profiles; 5 synthetic JDs; and independent
ground-truth labels. No real candidate information is used. Skill labels were
manually assigned by inspecting the authored text and record canonical literal
skill mentions. Relevance labels are manually assigned ordinal judgments for
all 75 candidate–JD pairs (0 = not relevant through 3 = strong relevance) and
are independent of matcher scores.

The evaluator validates that labels cover all dataset resumes/JDs, computes
exact skill-extraction confusion counts and per-skill/category metrics, and
evaluates each JD's matcher ordering against its relevance labels.

### Metrics

- **Precision**: correct extracted skill labels divided by all extracted labels.
- **Recall**: correct extracted skill labels divided by all ground-truth labels.
- **F1**: harmonic mean of precision and recall.
- **Micro average**: pools true/false decisions across skill labels.
- **Macro average**: calculates each skill metric independently, then gives
  every observed skill equal weight. Undefined precision/recall values use 0.
- **MRR**: mean reciprocal rank of the first candidate with relevance above 0;
  it ignores candidates after the first relevant result.
- **NDCG@K**: evaluates ordering using graded relevance and logarithmic rank
  discounts; it depends on the quality and consistency of ordinal labels.
- **Precision@K**: fraction of the first K candidates with relevance above 0;
  it treats every positive grade as relevant and ignores grade differences.

### Current synthetic benchmark

Run `.venv/bin/python -m src.evaluator` to regenerate the results. On the
included dataset, the current result is 96 true positives, 0 false positives,
and 0 false negatives: micro and macro precision, recall, and F1 are all
1.000. Ranking results are MRR **1.000**, NDCG@5 **0.946**, and Precision@5
**0.920** across five JDs. These are measurements of this exact synthetic
corpus, not estimates of real-world resume screening or hiring accuracy. The
corpus uses clear, literal skill mentions and is too small to represent the
variety, noise, formatting, and ambiguity found in real resumes.

Reports are written to `reports/evaluation/`: a JSON summary, Markdown report,
per-skill and per-query CSVs, resume-level error CSV, and plots for precision vs
recall, category F1, false-positive/false-negative counts, and candidate rank
comparisons.

No Version 1.0 source or Git history is present in this workspace. The original
tests do not contain a preserved Version 1.0 implementation, so no Version 1.0
comparison is claimed.

## Evidence and matching

Evidence source is determined by the resume section in which the literal skill
appears:

| Source | Meaning |
| --- | --- |
| Explicit skill | Listed in a skills, programming languages, frameworks, database, or tools section |
| Project-mentioned | Appears in a projects section |
| Experience-mentioned | Appears in work experience or internship sections |
| Education/certification | Appears in an education, certification, or license section |
| Unclassified mention | Appears outside a recognized section |

Evidence-strength values are heuristic labels for transparency only. They are
not calibrated probabilities and do not affect scoring. A project mention
indicates that the skill was mentioned in a project; it does not establish
professional proficiency.

The Version 1.0 scoring formula is preserved:

```text
Overall score = (70% × TF-IDF cosine similarity)
              + (30% × exact skill match)
```

The skill-match percentage is the number of exact matches among explicitly
required and preferred JD skills divided by the total number of those skills.
Required and preferred skills currently have equal weight. Unclassified JD
mentions do not enter this denominator. To preserve Version 1.0 behavior, a JD
consisting only of a bare skill list is treated as required. If the JD has no
classified skills, the skill-match component is zero. Aliases resolve to one
canonical skill and cannot earn duplicate points. Related technologies are not
aliases and do not count as exact matches.

## Project structure

```text
AI-Resume-Screening/
├── data/
│   ├── evaluation/
│   │   ├── evaluation_jds/
│   │   ├── ground_truth/
│   │   └── synthetic_resumes/
│   ├── job_description/
│   └── resumes/
├── notebooks/
│   └── day1_python.py
├── src/
│   ├── jd_parser.py
│   ├── evaluator.py
│   ├── matcher.py
│   ├── preprocessor.py
│   ├── resume_parser.py
│   └── skill_extractor.py
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

## Setup

The project uses Python 3.12 and the existing `.venv` when available. To
install dependencies into it:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

To activate the environment in a shell:

```bash
source .venv/bin/activate
```

## Run the application

From the project directory:

```bash
.venv/bin/python -m streamlit run app.py
```

Paste a job description, upload PDF resumes, and select **Analyze Resumes**.
Uploaded resumes are processed in memory and are not written to disk.

## Run tests

```bash
.venv/bin/python -m pytest -v
```

The tests use synthetic text and PDF data only.

## Known limitations

- Scanned/image-only PDFs need OCR; the current parser extracts embedded text.
- Section headings and skill aliases are rule-based and may miss unusual
  formatting, synonyms, or context.
- Short aliases such as `C`, `Go`, and `CV` are inherently ambiguous. They are
  accepted in a skills section or when programming context supports them; review
  their evidence snippets.
- Experience and education requirements are extracted only when explicit
  wording is present; they are not currently part of the score.
- TF-IDF and skill-overlap scores are heuristics. They do not measure skill
  proficiency, job performance, or candidate suitability.
- The application is not a substitute for a structured, fair human review.

## Version 1.3 improvement overview

The application now provides a dashboard, dedicated screening and comparison
views, synthetic evaluation analytics, and an About/System Information view.
A visible Light/Dark theme selector updates the application and chart styles.
Results remain available within the Streamlit session and can be exported as
CSV from the screening and comparison views.

PDF batch processing now validates file signatures and configured size limits,
skips unreadable PDFs individually, and detects duplicate resume content.
Repeated unchanged PDF extraction is cached in memory for at most eight
items. Cache entries contain extracted text only in process memory and are not
written to disk or application logs.

Set the optional per-file PDF size limit when launching the app:

```bash
RESUME_MAX_FILE_BYTES=10485760 .venv/bin/python -m streamlit run app.py
```

## Application workflow

1. Open **Resume Screening**.
2. Paste or upload a job description.
3. Upload one or more PDF resumes.
4. Select **Analyze resumes**.
5. Review ranked cards, evidence, missing skills, and the exported CSV.

The 70% TF-IDF plus 30% exact skill match formula is unchanged.

## Improvement reports

Detailed baseline and implementation evidence is available in:

- `reports/improvement/baseline_report.md`
- `reports/improvement/performance_comparison.md`
- `reports/improvement/implementation_report.md`
