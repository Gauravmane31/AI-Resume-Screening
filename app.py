from __future__ import annotations

import os
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.batch_processor import process_resume_batch
from src.evaluator import run_evaluation
from src.jd_parser import analyze_job_description, extract_jd_text
from src.matcher import CandidateMatch, match_resumes


st.set_page_config(
    page_title="AI Resume Screening",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_theme(theme: str) -> None:
    dark = theme == "Dark"
    colors = {
        "bg": "#0f172a" if dark else "#f6f8fc",
        "surface": "#172033" if dark else "#ffffff",
        "surface2": "#1e293b" if dark else "#edf2f7",
        "text": "#e6edf7" if dark else "#172033",
        "muted": "#a8b3c7" if dark else "#64748b",
        "border": "#314158" if dark else "#dfe6ef",
        "primary": "#6da7ff",
        "primary_dark": "#3b82f6",
        "success": "#34d399",
        "warning": "#fbbf24",
        "danger": "#fb7185",
    }
    st.markdown(
        f"""
        <style>
        :root {{
            --app-bg: {colors["bg"]}; --surface: {colors["surface"]};
            --surface2: {colors["surface2"]}; --text: {colors["text"]};
            --muted: {colors["muted"]}; --border: {colors["border"]};
            --primary: {colors["primary"]}; --primary-dark: {colors["primary_dark"]};
        }}
        .stApp {{ background: var(--app-bg); color: var(--text); }}
        [data-testid="stSidebar"] {{
            background: var(--surface); border-right: 1px solid var(--border);
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        div[data-testid="stMetric"], .screening-card {{
            background: var(--surface); border: 1px solid var(--border);
            border-radius: 14px; padding: 16px;
            box-shadow: 0 8px 24px rgba(15,23,42,.04);
        }}
        [data-testid="stExpander"] {{
            background: var(--surface); border: 1px solid var(--border);
            border-radius: 12px;
        }}
        .stTextArea textarea, .stTextInput input {{
            background: var(--surface); color: var(--text);
            border-color: var(--border);
        }}
        .stDataFrame {{ border: 1px solid var(--border); border-radius: 10px; }}
        h1, h2, h3, h4, p, label, span {{ color: var(--text); }}
        .muted {{ color: var(--muted); }}
        .score-strong {{ color: {colors["success"]}; font-weight: 700; }}
        .score-moderate {{ color: {colors["warning"]}; font-weight: 700; }}
        .score-weak {{ color: {colors["danger"]}; font-weight: 700; }}
        .primary-button .stButton > button {{
            background: var(--primary-dark); color: white; border: 0;
            border-radius: 9px; padding: .55rem 1.1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page_name: str) -> None:
    st.session_state["workspace"] = page_name


if "theme" not in st.session_state:
    st.session_state.theme = "Light"
if "workspace" not in st.session_state:
    st.session_state.workspace = "Dashboard"
if "screening_results" not in st.session_state:
    st.session_state.screening_results = []
if "screening_jd" not in st.session_state:
    st.session_state.screening_jd = ""
if "screening_activity" not in st.session_state:
    st.session_state.screening_activity = []

with st.sidebar:
    st.markdown("## Resume Intelligence")
    st.caption("Local screening workspace")
    theme = st.segmented_control(
        "Theme",
        options=["Light", "Dark"],
        default=st.session_state.theme,
        selection_mode="single",
    )
    if theme:
        st.session_state.theme = theme
    page = st.radio(
        "Workspace",
        ["Dashboard", "Resume Screening", "Candidate Comparison",
         "Evaluation & Analytics", "About"],
        label_visibility="collapsed",
        key="workspace",
    )
    st.divider()
    st.caption("Private by default · Processing stays local")

apply_theme(st.session_state.theme)


def get_theme_chart_colors() -> tuple[str, str, str]:
    if st.session_state.theme == "Dark":
        return "#0f172a", "#e6edf7", "#9fb3d3"
    return "#ffffff", "#172033", "#64748b"


def score_label(score: float) -> str:
    if score >= 75:
        return "Strong"
    if score >= 50:
        return "Moderate"
    return "Weak"


def results_dataframe(results: list[CandidateMatch]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Rank": rank,
                "Candidate": result["candidate_filename"],
                "Overall": round(result["overall_match_score"], 1),
                "TF-IDF": round(result["tfidf_score"], 1),
                "Skill Match": round(result["skill_match_score"], 1),
                "Matched Required": len(result["matching_required_skills"]),
                "Missing Required": len(result["missing_required_skills"]),
                "Matched Preferred": len(result["matching_preferred_skills"]),
            }
            for rank, result in enumerate(results, start=1)
        ]
    )


def show_empty_state(title: str, description: str) -> None:
    st.markdown(
        f'<div class="screening-card"><h3>{title}</h3>'
        f'<p class="muted">{description}</p></div>',
        unsafe_allow_html=True,
    )


if page == "Dashboard":
    st.title("Recruitment dashboard")
    st.caption("A local overview of the screening activity in this session.")

    results = st.session_state.screening_results
    scores = [result["overall_match_score"] for result in results]
    skill_scores = [result["skill_match_score"] for result in results]
    activity = st.session_state.screening_activity

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates ranked", len(results))
    c2.metric("Screening runs", len(activity))
    c3.metric(
        "Average match",
        f"{sum(scores) / len(scores):.1f}%" if scores else "—",
    )
    c4.metric(
        "Average skill match",
        f"{sum(skill_scores) / len(skill_scores):.1f}%" if skill_scores else "—",
    )

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Match score distribution")
        if scores:
            face, text, grid = get_theme_chart_colors()
            fig, ax = plt.subplots(figsize=(7, 3.2))
            fig.patch.set_facecolor(face)
            ax.set_facecolor(face)
            ax.hist(scores, bins=10, range=(0, 100), color="#4f83cc", edgecolor=face)
            ax.set_xlabel("Overall match score", color=text)
            ax.set_ylabel("Candidates", color=text)
            ax.tick_params(colors=text)
            ax.spines["bottom"].set_color(grid)
            ax.spines["left"].set_color(grid)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            st.pyplot(fig, clear_figure=True)
        else:
            show_empty_state(
                "No match distribution yet",
                "Upload resumes and enter a job description to generate scores.",
            )
    with right:
        st.subheader("Recent activity")
        if activity:
            for item in reversed(activity[-5:]):
                st.markdown(
                    f"<div class='screening-card'><strong>{item['count']} candidate(s)</strong>"
                    f"<br><span class='muted'>{item['time']}</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            show_empty_state(
                "No recent screenings",
                "A new screening will appear here for this session.",
            )

    st.subheader("Quick actions")
    qa1, qa2 = st.columns(2)
    qa1.button(
        "Start resume screening",
        key="quick_screen",
        type="primary",
        on_click=navigate_to,
        args=("Resume Screening",),
    )
    qa2.button(
        "View evaluation",
        key="quick_eval",
        on_click=navigate_to,
        args=("Evaluation & Analytics",),
    )


elif page == "Resume Screening":
    st.title("Resume screening")
    st.caption("Upload resumes, describe the role, and review ranked candidates.")

    jd_column, resume_column = st.columns([1.15, 0.85])
    with jd_column:
        st.subheader("1. Job description")
        job_description = st.text_area(
            "Paste the job description",
            value=st.session_state.screening_jd,
            height=220,
            placeholder="Paste responsibilities, required skills, and preferred skills...",
        )
        jd_file = st.file_uploader(
            "Or upload a JD text file",
            type=["txt"],
            key="jd_upload",
        )
        if jd_file is not None:
            try:
                job_description = jd_file.getvalue().decode("utf-8")
            except UnicodeDecodeError:
                st.error("The JD file must contain UTF-8 text.")
                job_description = ""
    with resume_column:
        st.subheader("2. Candidate resumes")
        uploaded_files = st.file_uploader(
            "Upload PDF resumes",
            type=["pdf"],
            accept_multiple_files=True,
            help="PDF files only. Each file is processed locally.",
        )
        st.caption("PDF only · 10 MB per file by default")

    st.markdown('<div class="primary-button">', unsafe_allow_html=True)
    analyze = st.button("Analyze resumes", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if analyze:
        try:
            cleaned_jd = extract_jd_text(job_description)
            jd_analysis = analyze_job_description(cleaned_jd)
        except (TypeError, ValueError) as error:
            st.error(str(error))
        else:
            if not uploaded_files:
                st.error("Upload at least one PDF resume to continue.")
            else:
                max_bytes = int(os.getenv("RESUME_MAX_FILE_BYTES", str(10 * 1024 * 1024)))
                file_map = {
                    uploaded.name: uploaded.getvalue()
                    for uploaded in uploaded_files
                }
                resume_texts, file_statuses = process_resume_batch(
                    file_map,
                    max_file_bytes=max_bytes,
                )

                for status in file_statuses:
                    if status["status"] == "error":
                        st.error(f"{status['filename']}: {status['message']}")
                    elif status["status"] == "duplicate":
                        st.warning(f"{status['filename']}: {status['message']}")

                if resume_texts:
                    progress = st.progress(0, text="Ranking candidates...")
                    results = match_resumes(cleaned_jd, resume_texts)
                    progress.progress(100, text="Ranking complete")
                    st.session_state.screening_results = results
                    st.session_state.screening_jd = cleaned_jd
                    st.session_state.screening_activity.append(
                        {
                            "count": len(results),
                            "time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                        }
                    )
                    st.success(f"Analyzed {len(results)} readable resume(s).")

                    st.subheader("Role requirements")
                    if jd_analysis["required_skills"]:
                        st.markdown(
                            "**Required:** " + " · ".join(
                                f"`{skill}`" for skill in jd_analysis["required_skills"]
                            )
                        )
                    if jd_analysis["preferred_skills"]:
                        st.markdown(
                            "**Preferred:** " + " · ".join(
                                f"`{skill}`" for skill in jd_analysis["preferred_skills"]
                            )
                        )

    results = st.session_state.screening_results
    if results:
        st.divider()
        st.subheader("Ranked candidates")
        table = results_dataframe(results)
        st.dataframe(table, hide_index=True, use_container_width=True)

        csv = table.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            data=csv,
            file_name="candidate_rankings.csv",
            mime="text/csv",
        )

        for rank, result in enumerate(results, start=1):
            strength = score_label(result["overall_match_score"])
            with st.expander(
                f"#{rank}  {result['candidate_filename']}  ·  "
                f"{result['overall_match_score']:.1f}%  {strength}",
                expanded=(rank == 1),
            ):
                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Overall match", f"{result['overall_match_score']:.1f}%"
                )
                metric_columns[1].metric("TF-IDF", f"{result['tfidf_score']:.1f}%")
                metric_columns[2].metric(
                    "Skill match", f"{result['skill_match_score']:.1f}%"
                )
                st.progress(
                    min(1.0, result["overall_match_score"] / 100),
                    text=f"{strength} match",
                )
                st.caption(result["score_explanation"])

                detail_left, detail_right = st.columns(2)
                with detail_left:
                    st.markdown("**Matched required skills**")
                    st.write(
                        ", ".join(result["matching_required_skills"]) or "None detected"
                    )
                    st.markdown("**Missing required skills**")
                    st.write(
                        ", ".join(result["missing_required_skills"]) or "None"
                    )
                with detail_right:
                    st.markdown("**Matched preferred skills**")
                    st.write(
                        ", ".join(result["matching_preferred_skills"]) or "None detected"
                    )
                    st.markdown("**Missing preferred skills**")
                    st.write(
                        ", ".join(result["missing_preferred_skills"]) or "None"
                    )

                st.markdown("**Supporting evidence**")
                if result["supporting_evidence_snippets"]:
                    for item in result["supporting_evidence_snippets"]:
                        st.markdown(f"- **{item['skill']}** — {item['snippet']}")
                        st.caption(
                            f"{item['section']} · "
                            f"{item['evidence_category'].replace('_', ' ')}"
                        )
                else:
                    st.write("No exact JD skill evidence found.")
    else:
        show_empty_state(
            "Ready to screen candidates",
            "Enter a job description and upload one or more PDF resumes.",
        )


elif page == "Candidate Comparison":
    st.title("Candidate comparison")
    results = st.session_state.screening_results
    if not results:
        show_empty_state(
            "No candidates to compare",
            "Complete a resume screening run before opening comparison.",
        )
    else:
        table = results_dataframe(results)
        st.dataframe(table, hide_index=True, use_container_width=True)

        face, text, grid = get_theme_chart_colors()
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor(face)
        ax.set_facecolor(face)
        names = [result["candidate_filename"] for result in results]
        x = range(len(results))
        ax.bar(x, [result["overall_match_score"] for result in results],
               color="#4f83cc", label="Overall")
        ax.bar([item + 0.32 for item in x],
               [result["skill_match_score"] for result in results],
               width=0.32, color="#34d399", label="Skill match")
        ax.bar([item + 0.64 for item in x],
               [result["tfidf_score"] for result in results],
               width=0.32, color="#f59e0b", label="TF-IDF")
        ax.set_xticks([item + 0.32 for item in x])
        ax.set_xticklabels(names, rotation=35, ha="right", color=text)
        ax.set_ylim(0, 100)
        ax.tick_params(colors=text)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.spines["left"].set_color(grid)
        ax.legend(facecolor=face, labelcolor=text)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)


elif page == "Evaluation & Analytics":
    st.title("Evaluation & analytics")
    st.caption("Synthetic benchmark results are separate from candidate match scores.")

    @st.cache_data(ttl=3600)
    def cached_evaluation():
        return run_evaluation()

    if st.button("Run synthetic evaluation", type="primary"):
        try:
            evaluation = cached_evaluation()
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not run evaluation: {error}")
        else:
            micro = evaluation["skill_evaluation"]["micro_average"]
            macro = evaluation["skill_evaluation"]["macro_average"]
            ranking = evaluation["ranking_evaluation"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Micro precision", f"{micro['precision']:.3f}")
            c2.metric("Micro recall", f"{micro['recall']:.3f}")
            c3.metric("Micro F1", f"{micro['f1']:.3f}")
            c4.metric("Macro F1", f"{macro['f1']:.3f}")

            r1, r2, r3 = st.columns(3)
            r1.metric("MRR", f"{ranking['mean_reciprocal_rank']:.3f}")
            r2.metric("NDCG@5", f"{ranking['mean_ndcg']['ndcg_at_5']:.3f}")
            r3.metric(
                "Precision@5",
                f"{ranking['mean_precision_at_k']['precision_at_5']:.3f}",
            )
            size = evaluation["dataset_size"]
            st.info(
                f"{size['resumes']} synthetic resumes · "
                f"{size['job_descriptions']} job descriptions · "
                f"{size['candidate_jd_pairs']} labeled pairs"
            )
            st.markdown("**Known limitations**")
            for limitation in evaluation["limitations"]:
                st.write(f"- {limitation}")
    else:
        show_empty_state(
            "Evaluation has not been run in this view",
            "Run the synthetic benchmark to inspect actual, reproducible metrics.",
        )


else:
    st.title("About the system")
    st.markdown(
        """
        ### Transparent, local decision support

        This application extracts text from PDFs, identifies canonical skills,
        analyzes job-description requirements, and ranks candidates using:

        `Overall = 70% TF-IDF similarity + 30% exact skill match`

        Skill evidence and scores do not establish proficiency or suitability.
        Human review is required. Resumes are processed in memory and are not
        uploaded to external services.

        **No external API or API key is required.**
        """
    )
    st.markdown("### Architecture")
    st.write(
        "Streamlit UI → PDF parser / batch processor → JD parser → "
        "skill extractor → TF-IDF matcher → ranked results"
    )
