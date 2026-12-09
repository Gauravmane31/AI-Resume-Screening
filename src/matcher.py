from collections.abc import Mapping
from typing import TypedDict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.jd_parser import analyze_job_description
from src.preprocessor import preprocess_text, sanitize_text_for_matching
from src.skill_extractor import SkillEvidence, extract_skill_evidence


class CandidateMatch(TypedDict):
    candidate_filename: str
    tfidf_score: float
    skill_match_score: float
    overall_match_score: float
    matching_skills: list[str]
    missing_skills: list[str]
    exact_matching_skills: list[str]
    matching_required_skills: list[str]
    matching_preferred_skills: list[str]
    missing_required_skills: list[str]
    missing_preferred_skills: list[str]
    explicit_skills: list[str]
    project_mentioned_skills: list[str]
    experience_mentioned_skills: list[str]
    education_or_certification_skills: list[str]
    supporting_evidence_snippets: list[SkillEvidence]
    score_explanation: str


def match_resumes(
    job_description: str,
    resumes: Mapping[str, str],
) -> list[CandidateMatch]:
    """Rank resumes using TF-IDF similarity and overlap with JD skills.

    Scores are heuristic relevance indicators, not hiring probabilities or
    recommendations. The skill contribution is zero when no JD skills are found.
    """
    if not isinstance(job_description, str):
        raise TypeError("Job description must be a string.")
    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")
    if not isinstance(resumes, Mapping):
        raise TypeError("Resumes must map candidate filenames to resume text.")

    jd_analysis = analyze_job_description(job_description)
    filenames = list(resumes)
    if any(not isinstance(filename, str) for filename in filenames):
        raise TypeError("Every candidate filename must be a string.")
    if any(not isinstance(text, str) for text in resumes.values()):
        raise TypeError("Every resume must contain text as a string.")
    if not resumes:
        return []

    cleaned_jd = preprocess_text(jd_analysis["cleaned_text"])
    sanitized_resumes = {
        name: sanitize_text_for_matching(resumes[name], is_resume=True)
        for name in filenames
    }
    cleaned_resumes = [preprocess_text(sanitized_resumes[name]) for name in filenames]
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)[a-z0-9]+(?:[.+#-][a-z0-9+#-]*)*|[+#]"
    )

    if cleaned_jd or any(cleaned_resumes):
        vectors = vectorizer.fit_transform([cleaned_jd, *cleaned_resumes])
        tfidf_scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()
    else:
        tfidf_scores = [0.0] * len(filenames)

    jd_skills = jd_analysis["mentioned_skills"]
    score_skills = (
        jd_analysis["required_skills"] + jd_analysis["preferred_skills"]
    )
    results: list[CandidateMatch] = []

    for filename, tfidf_score in zip(filenames, tfidf_scores):
        resume_evidence = extract_skill_evidence(sanitized_resumes[filename])
        resume_skills = {item["skill"] for item in resume_evidence}
        matching_skills = [skill for skill in jd_skills if skill in resume_skills]
        matching_required = [
            skill
            for skill in jd_analysis["required_skills"]
            if skill in resume_skills
        ]
        matching_preferred = [
            skill
            for skill in jd_analysis["preferred_skills"]
            if skill in resume_skills
        ]
        missing_required = [
            skill
            for skill in jd_analysis["required_skills"]
            if skill not in resume_skills
        ]
        missing_preferred = [
            skill
            for skill in jd_analysis["preferred_skills"]
            if skill not in resume_skills
        ]
        missing_skills = missing_required + missing_preferred
        exact_score_skills = set(matching_required + matching_preferred)
        skill_score = (
            100.0 * len(exact_score_skills) / len(score_skills)
            if score_skills
            else 0.0
        )
        tfidf_percentage = min(100.0, max(0.0, float(tfidf_score) * 100.0))
        skill_score = min(100.0, max(0.0, skill_score))
        overall_score = min(
            100.0,
            max(0.0, 0.7 * tfidf_percentage + 0.3 * skill_score),
        )

        source_skills = {
            "explicit_skill": set(),
            "project_mentioned": set(),
            "experience_mentioned": set(),
            "education_or_certification": set(),
        }
        for item in resume_evidence:
            if item["evidence_source"] in source_skills:
                source_skills[item["evidence_source"]].add(item["skill"])
        relevant_evidence = [
            item for item in resume_evidence if item["skill"] in matching_skills
        ]
        score_explanation = (
            f"Overall score = 70% TF-IDF similarity "
            f"({tfidf_percentage:.1f}%) + 30% exact skill match "
            f"({skill_score:.1f}%). {len(exact_score_skills)} of "
            f"{len(score_skills)} explicitly required or preferred skills matched. "
            "Unclassified JD mentions do not affect skill match. Skill mentions "
            "are evidence of mention, not proof of proficiency."
        )

        results.append(
            {
                "candidate_filename": filename,
                "tfidf_score": tfidf_percentage,
                "skill_match_score": skill_score,
                "overall_match_score": overall_score,
                "matching_skills": matching_skills,
                "missing_skills": missing_skills,
                "exact_matching_skills": matching_skills,
                "matching_required_skills": matching_required,
                "matching_preferred_skills": matching_preferred,
                "missing_required_skills": missing_required,
                "missing_preferred_skills": missing_preferred,
                "explicit_skills": sorted(source_skills["explicit_skill"]),
                "project_mentioned_skills": sorted(
                    source_skills["project_mentioned"]
                ),
                "experience_mentioned_skills": sorted(
                    source_skills["experience_mentioned"]
                ),
                "education_or_certification_skills": sorted(
                    source_skills["education_or_certification"]
                ),
                "supporting_evidence_snippets": relevant_evidence,
                "score_explanation": score_explanation,
            }
        )

    return sorted(
        results,
        key=lambda result: (
            -result["overall_match_score"],
            -result["tfidf_score"],
            result["candidate_filename"].casefold(),
        ),
    )