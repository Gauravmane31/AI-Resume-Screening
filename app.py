from collections import defaultdict
from io import BytesIO

import pandas as pd
import streamlit as st

from src.jd_parser import analyze_job_description, extract_jd_text
from src.evaluator import run_evaluation
from src.matcher import CandidateMatch, match_resumes
from src.resume_parser import extract_resume_text

st.set_page_config(page_title="AI Resume Screening System", page_icon="📄")
st.title("AI Resume Screening System")
st.write(
    "Compare resume text with a job description using transparent, heuristic "
    "relevance scores. A skill mention is not proof of proficiency; human review "
    "is required. Scores are not hiring probabilities."
)

job_description = st.text_area(
    "Job Description",
    height=240,
    placeholder="Paste the role responsibilities and requirements here.",
)
uploaded_files = st.file_uploader(
    "Upload candidate resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True,
)


def _show_candidate_details(result: CandidateMatch) -> None:
    with st.expander(result["candidate_filename"]):
        score_columns = st.columns(3)
        score_columns[0].metric(
            "Overall match", f"{result['overall_match_score']:.1f}%"
        )
        score_columns[1].metric("TF-IDF", f"{result['tfidf_score']:.1f}%")
        score_columns[2].metric(
            "Skill match", f"{result['skill_match_score']:.1f}%"
        )
        st.info(result["score_explanation"])

        st.markdown("**Exact matching skills**")
        st.write(
            ", ".join(result["exact_matching_skills"])
            if result["exact_matching_skills"]
            else "None detected"
        )

        st.markdown("**Missing required skills**")
        st.write(
            ", ".join(result["missing_required_skills"])
            if result["missing_required_skills"]
            else "None"
        )

        st.markdown("**Missing preferred skills**")
        st.write(
            ", ".join(result["missing_preferred_skills"])
            if result["missing_preferred_skills"]
            else "None"
        )

        evidence_columns = st.columns(2)
        evidence_columns[0].markdown("**Explicitly listed skills**")
        evidence_columns[0].write(
            ", ".join(result["explicit_skills"])
            if result["explicit_skills"]
            else "None detected"
        )
        evidence_columns[0].markdown("**Project-mentioned skills**")
        evidence_columns[0].write(
            ", ".join(result["project_mentioned_skills"])
            if result["project_mentioned_skills"]
            else "None detected"
        )
        evidence_columns[1].markdown("**Experience-mentioned skills**")
        evidence_columns[1].write(
            ", ".join(result["experience_mentioned_skills"])
            if result["experience_mentioned_skills"]
            else "None detected"
        )
        evidence_columns[1].markdown("**Education/certification mentions**")
        evidence_columns[1].write(
            ", ".join(result["education_or_certification_skills"])
            if result["education_or_certification_skills"]
            else "None detected"
        )

        st.markdown("**Supporting evidence**")
        if result["supporting_evidence_snippets"]:
            for item in result["supporting_evidence_snippets"]:
                st.write(f"**{item['skill']}** — “{item['snippet']}”")
                st.caption(
                    f"{item['section']} · {item['evidence_category'].replace('_', ' ')} "
                    f"· evidence strength {item['confidence']:.0%}"
                )
        else:
            st.write("No exact JD skill evidence found in this resume.")


if st.button("Analyze Resumes", type="primary"):
    try:
        cleaned_jd = extract_jd_text(job_description)
        jd_analysis = analyze_job_description(cleaned_jd)
    except (TypeError, ValueError) as error:
        st.error(str(error))
    else:
        if jd_analysis["required_skills"]:
            st.write(
                "**Required skills:** "
                + ", ".join(jd_analysis["required_skills"])
            )
        if jd_analysis["preferred_skills"]:
            st.write(
                "**Preferred skills:** "
                + ", ".join(jd_analysis["preferred_skills"])
            )
        if jd_analysis["unclassified_skills"]:
            st.caption(
                "Unclassified JD mentions are shown for context but are not "
                "treated as requirements or included in skill match."
            )

        if jd_analysis["experience_requirements"]:
            st.write(
                "**Experience requirements:** "
                + " · ".join(jd_analysis["experience_requirements"])
            )
        if jd_analysis["education_requirements"]:
            st.write(
                "**Education requirements:** "
                + " · ".join(jd_analysis["education_requirements"])
            )

        if not uploaded_files:
            st.error("Upload at least one PDF resume to continue.")
        else:
            with st.spinner("Extracting text and ranking resumes..."):
                resume_texts: dict[str, str] = {}
                skipped_files = []
                filename_counts: defaultdict[str, int] = defaultdict(int)

                for uploaded_file in uploaded_files:
                    extracted_text = extract_resume_text(
                        BytesIO(uploaded_file.getvalue())
                    )
                    if not extracted_text:
                        skipped_files.append(uploaded_file.name)
                        continue

                    filename_counts[uploaded_file.name] += 1
                    suffix = filename_counts[uploaded_file.name]
                    candidate_name = (
                        uploaded_file.name
                        if suffix == 1
                        else f"{uploaded_file.name} ({suffix})"
                    )
                    resume_texts[candidate_name] = extracted_text

                if skipped_files:
                    st.warning(
                        "Could not extract text from: "
                        + ", ".join(skipped_files)
                        + ". These files were skipped."
                    )

                if not resume_texts:
                    st.error("No readable resume text was found in the uploaded PDFs.")
                else:
                    results = match_resumes(cleaned_jd, resume_texts)
                    st.success(f"Analyzed {len(results)} resume(s).")
                    st.caption(
                        "Score = 70% TF-IDF similarity + 30% exact skill match "
                        "over required and preferred JD skills. Evidence strength "
                        "is displayed but does not change the formula. Human review "
                        "is required; scores are not hiring probabilities."
                    )

                    score_table = pd.DataFrame(
                        [
                            {
                                "Rank": rank,
                                "Candidate": result["candidate_filename"],
                                "Overall Match Score": (
                                    f"{result['overall_match_score']:.1f}%"
                                ),
                                "TF-IDF Score": f"{result['tfidf_score']:.1f}%",
                                "Skill Match Score": (
                                    f"{result['skill_match_score']:.1f}%"
                                ),
                            }
                            for rank, result in enumerate(results, start=1)
                        ]
                    )
                    st.dataframe(score_table, hide_index=True, use_container_width=True)
                    st.subheader("Candidate details")
                    for result in results:
                        _show_candidate_details(result)

with st.expander("Synthetic evaluation benchmark (separate from candidate scores)"):
    st.write(
        "Run the hand-labeled synthetic benchmark to inspect extraction and "
        "ranking metrics. These results are not hiring accuracy estimates."
    )
    if st.button("Run evaluation benchmark", key="run_synthetic_evaluation"):
        try:
            evaluation = run_evaluation()
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not run evaluation: {error}")
        else:
            skill_metrics = evaluation["skill_evaluation"]
            ranking_metrics = evaluation["ranking_evaluation"]
            micro = skill_metrics["micro_average"]
            metric_columns = st.columns(3)
            metric_columns[0].metric("Precision", f"{micro['precision']:.3f}")
            metric_columns[1].metric("Recall", f"{micro['recall']:.3f}")
            metric_columns[2].metric("F1-score", f"{micro['f1']:.3f}")

            st.markdown("**Ranking evaluation**")
            st.write(
                f"MRR: {ranking_metrics['mean_reciprocal_rank']:.3f} · "
                f"NDCG@5: {ranking_metrics['mean_ndcg']['ndcg_at_5']:.3f} · "
                f"Precision@5: "
                f"{ranking_metrics['mean_precision_at_k']['precision_at_5']:.3f}"
            )
            size = evaluation["dataset_size"]
            st.caption(
                f"{size['resumes']} synthetic resumes · "
                f"{size['job_descriptions']} JDs · "
                f"{size['candidate_jd_pairs']} manually labeled candidate-JD pairs"
            )
            st.markdown("**Limitations**")
            for limitation in evaluation["limitations"]:
                st.write(f"- {limitation}")
            st.caption("Reports and plots saved under reports/evaluation/.")