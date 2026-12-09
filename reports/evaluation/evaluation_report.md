# Synthetic Evaluation Report

- Resumes: 15
- Job descriptions: 5
- Candidate-JD labels: 75

## Skill extraction

| Metric | Micro average | Macro average |
| --- | ---: | ---: |
| Precision | 1.0000 | 1.0000 |
| Recall | 1.0000 | 1.0000 |
| F1 | 1.0000 | 1.0000 |

Counts: TP=96, FP=0, FN=0.

### Per-skill metrics

| Skill | Category | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AWS | Tools and Platforms | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| C | Programming Languages | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| C++ | Programming Languages | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| CSS | Web Development | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Deep Learning | Data Science and Machine Learning | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Django | Web Development | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Docker | Tools and Platforms | 7 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Express.js | Web Development | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| FastAPI | Web Development | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Git | Tools and Platforms | 8 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Go | Programming Languages | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| HTML | Web Development | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Java | Programming Languages | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| JavaScript | Programming Languages | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Linux | Tools and Platforms | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Machine Learning | Data Science and Machine Learning | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Matplotlib | Data Science and Machine Learning | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| MongoDB | Databases | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| MySQL | Databases | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Natural Language Processing | Data Science and Machine Learning | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Node.js | Web Development | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| NumPy | Data Science and Machine Learning | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Oracle | Databases | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Pandas | Data Science and Machine Learning | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| PostgreSQL | Databases | 8 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| PyTorch | Data Science and Machine Learning | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Python | Programming Languages | 8 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| React | Web Development | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| SQL | Databases | 9 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Scikit-learn | Data Science and Machine Learning | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| Seaborn | Data Science and Machine Learning | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| TensorFlow | Data Science and Machine Learning | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| TypeScript | Programming Languages | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |

## Ranking quality

- MRR: 1.0000
- Mean NDCG@1: 1.0000
- Mean NDCG@3: 0.9555
- Mean NDCG@5: 0.9457
- Mean Precision@1: 1.0000
- Mean Precision@3: 0.9333
- Mean Precision@5: 0.9200

## Interpretation and limitations

These results describe only this small synthetic benchmark. They do not establish real-world hiring accuracy, candidate quality, calibration, or fairness.

- Precision is the share of extracted labels that are correct; recall is the share of gold labels recovered; F1 is their harmonic mean.
- Macro averages weight each skill equally; micro averages pool all skill decisions and therefore favor frequent labels.
- MRR rewards placing the first relevant candidate early but ignores the remainder of the ranking.
- NDCG rewards highly relevant candidates near the top using graded labels and logarithmic rank discounts.
- Precision@K counts any positive relevance label as relevant and does not distinguish relevance grades.

## Version comparison

Version 1.0 source/history is not present in this workspace, so no Version 1.0 benchmark result is reported.

## Frequent extraction errors

False positives: none

False negatives: none
