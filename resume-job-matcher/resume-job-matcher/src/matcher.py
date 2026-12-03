"""Resume-to-job-description matcher.

Scores how well a resume fits each job description using TF-IDF cosine
similarity, extracts skills from a curated taxonomy, and reports which
required skills the resume is missing.

Usage:
    python -m src.matcher --resume data/sample_resume.txt --jobs data/jobs.json
"""
import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated skill taxonomy: canonical name -> surface forms found in text.
SKILL_TAXONOMY = {
    "Python": [r"python"],
    "SQL": [r"sql", r"mysql", r"postgres(?:ql)?"],
    "Java": [r"java(?!script)"],
    "C++": [r"c\+\+"],
    "JavaScript": [r"javascript", r"\bjs\b"],
    "React": [r"react(?:\.js|js)?"],
    "Node.js": [r"node\.?js", r"\bnode\b"],
    "MongoDB": [r"mongodb", r"mongo"],
    "Git": [r"\bgit\b", r"github"],
    "Docker": [r"docker"],
    "AWS": [r"aws", r"amazon web services"],
    "Spark": [r"spark", r"pyspark"],
    "Airflow": [r"airflow"],
    "ETL": [r"etl", r"data pipelines?"],
    "Pandas": [r"pandas"],
    "scikit-learn": [r"scikit[- ]learn", r"sklearn"],
    "Machine Learning": [r"machine learning", r"\bml\b"],
    "NLP": [r"\bnlp\b", r"natural language processing"],
    "REST APIs": [r"rest(?:ful)? api", r"\bapis?\b"],
    "Data Modeling": [r"data model(?:ing|ling)", r"dimensional model"],
}

STOPWORDS = "english"


@dataclass
class MatchResult:
    job_title: str
    company: str
    similarity: float
    matched_skills: list
    missing_skills: list


def extract_skills(text: str) -> set[str]:
    lowered = text.lower()
    found = set()
    for canonical, patterns in SKILL_TAXONOMY.items():
        if any(re.search(p, lowered) for p in patterns):
            found.add(canonical)
    return found


def score_jobs(resume: str, jobs: list[dict]) -> list[MatchResult]:
    corpus = [resume] + [j["description"] for j in jobs]
    vectorizer = TfidfVectorizer(stop_words=STOPWORDS, ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(matrix[0], matrix[1:]).ravel()

    resume_skills = extract_skills(resume)
    results = []
    for job, sim in zip(jobs, similarities):
        required = extract_skills(job["description"])
        results.append(MatchResult(
            job_title=job["title"],
            company=job["company"],
            similarity=round(float(sim), 4),
            matched_skills=sorted(required & resume_skills),
            missing_skills=sorted(required - resume_skills),
        ))
    return sorted(results, key=lambda r: r.similarity, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank job descriptions against a resume.")
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    resume = args.resume.read_text(encoding="utf-8")
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    results = score_jobs(resume, jobs)[: args.top]

    print(f"Resume skills detected: {sorted(extract_skills(resume))}\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r.job_title} @ {r.company}  |  similarity {r.similarity:.3f}")
        print(f"   matched: {', '.join(r.matched_skills) or 'none'}")
        print(f"   missing: {', '.join(r.missing_skills) or 'none'}\n")


if __name__ == "__main__":
    main()
