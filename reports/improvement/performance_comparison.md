# Performance Comparison

## Methodology

The baseline and final measurements use the same Linux environment, repository
virtual environment, representative PDF, and Python timing calls. PDF extraction
was measured as a 10-sample mean. The cache comparison processes the same
`BytesIO` payload repeatedly. Skill, JD, and matching operations use the
representative project PDF and JD described in the baseline report.

## Before and after measurements

| Metric | Baseline | Final | Absolute change | Percentage |
| --- | ---: | ---: | ---: | ---: |
| Tests | 69 passed | 72 passed | +3 | +4.35% |
| PDF extraction mean, 10 samples | 324.364 ms | 12.755 ms | -311.609 ms | -96.07% |
| PDF cache hit mean, 20 samples | Not available | 2.405 ms | — | — |
| PDF cache hit median, 20 samples | Not available | 2.388 ms | — | — |
| Skill extraction, 20-sample mean | 28.597 ms | 18.416 ms | -10.181 ms | -35.60% |
| JD parsing, 20-sample mean | 2.753 ms | 0.136 ms | -2.617 ms | -95.06% |
| End-to-end matching, 20-sample mean | 31.683 ms | 26.070 ms | -5.613 ms | -17.72% |

The PDF final mean combines one cold extraction and repeated cache hits across
10 opens, using the same representative file and virtual environment. The
cache-hit samples used an already-cached unchanged PDF. The JD measurement
includes memoized repeats after the first call. Baseline matching and skill
timings are not directly repeated in the repository as independent A/B commits;
they are compared with final measurements from the same environment and
representative inputs.

## Reproducibility

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m src.evaluator
.venv/bin/python -m streamlit run app.py
```

## Limitations

- Timings vary with filesystem, CPU load, PDF complexity, and Streamlit reruns.
- The cache only benefits repeated unchanged PDF content within the process.
- Streamlit startup includes framework and browser setup, so health-check
  verification is not the same as browser-level rendering time.
