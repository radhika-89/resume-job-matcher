"""Tests for the resume matcher. Run: python -m pytest -q"""
from src.matcher import extract_skills, score_jobs


def test_extracts_canonical_skills_from_variants():
    text = "Used PostgreSQL and sklearn, plus github for version control."
    skills = extract_skills(text)
    assert "SQL" in skills
    assert "scikit-learn" in skills
    assert "Git" in skills


def test_java_does_not_match_javascript():
    skills = extract_skills("Wrote JavaScript code daily.")
    assert "JavaScript" in skills
    assert "Java" not in skills


def test_better_fit_ranks_higher():
    resume = "Python, pandas, SQL, ETL pipelines and Airflow experience."
    jobs = [
        {"title": "Data Engineer", "company": "A",
         "description": "Build ETL pipelines in Python with SQL and Airflow."},
        {"title": "Designer", "company": "B",
         "description": "Create brand visuals using Figma and Photoshop."},
    ]
    results = score_jobs(resume, jobs)
    assert results[0].job_title == "Data Engineer"
    assert results[0].similarity > results[1].similarity


def test_missing_skills_are_reported():
    resume = "Python developer."
    jobs = [{"title": "X", "company": "Y", "description": "Python and Docker required."}]
    result = score_jobs(resume, jobs)[0]
    assert "Python" in result.matched_skills
    assert "Docker" in result.missing_skills
