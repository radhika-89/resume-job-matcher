# Resume–Job Description Matcher

A small NLP tool that compares a resume against one or more job descriptions. It ranks the jobs by how closely their text matches the resume, and for each job it lists which required skills the resume covers and which it is missing.

---

## 1. Features

- **Job ranking:** scores every job description against the resume using TF-IDF vectors and cosine similarity.
- **Skill extraction:** finds skills in both the resume and each job description using a curated taxonomy. Variants such as `PostgreSQL`, `postgres` and `mysql` are all mapped to `SQL`.
- **Skill-gap report:** for each job, lists matched skills and missing skills.
- **Command-line interface:** takes a resume file and a JSON file of jobs, and prints the top results.

---

## 2. Project structure

```
resume-job-matcher/
├── README.md                 this documentation
├── requirements.txt          Python dependencies
├── src/
│   ├── __init__.py
│   └── matcher.py            matching logic and CLI
├── data/
│   ├── sample_resume.txt     example resume (plain text)
│   └── jobs.json             example job descriptions
└── tests/
    ├── __init__.py
    └── test_matcher.py       unit tests
```

---

## 3. Installation

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

Dependencies:

| Package | Purpose |
|---|---|
| scikit-learn | TF-IDF vectoriser and cosine similarity |
| pandas | listed for compatibility; not required by `matcher.py` |
| pytest | running the tests |

---

## 4. Usage

### Run the matcher

```bash
python -m src.matcher --resume data/sample_resume.txt --jobs data/jobs.json
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--resume` | yes | — | Path to a plain-text resume file (UTF-8). |
| `--jobs` | yes | — | Path to a JSON file containing a list of job objects (see section 5). |
| `--top` | no | `5` | Number of top-ranked jobs to print. |

### Example output

```
Resume skills detected: ['Data Modeling', 'Git', 'Java', 'JavaScript', 'Machine Learning', 'MongoDB', 'NLP', 'Python', 'REST APIs', 'React', 'SQL', 'scikit-learn']

1. Full Stack Developer Intern @ Example Web Co  |  similarity 0.137
   matched: Git, JavaScript, MongoDB, REST APIs, React
   missing: Node.js

2. Machine Learning Intern @ Example AI Labs  |  similarity 0.132
   matched: Git, Machine Learning, NLP, Python, REST APIs, scikit-learn
   missing: Pandas
...
```

### Run the tests

```bash
python -m pytest -q
```

---

## 5. Input format

### Resume

A plain-text file. Any layout works, because the matcher reads the words and does not parse sections. Keeping skill names spelled out in full (for example "Python", "SQL", "Machine Learning") gives the most accurate results.

### Jobs

A JSON array. Each object needs three string fields:

```json
[
  {
    "title": "Data Engineer Intern",
    "company": "Example Analytics",
    "description": "Build and maintain ETL data pipelines. Strong SQL and Python skills required."
  }
]
```

| Field | Description |
|---|---|
| `title` | Job title, shown in the output. |
| `company` | Company name, shown in the output. |
| `description` | Full job description text. Skills are extracted from this field. |

---

## 6. How it works

The pipeline runs in four steps:

1. **Vectorise the text.** The resume and all job descriptions are passed to a `TfidfVectorizer` together, so that they share one vocabulary. The vectoriser is configured as follows:
   - `stop_words="english"` removes common words such as "the" and "and".
   - `ngram_range=(1, 2)` treats both single words and two-word phrases as features, so "machine learning" counts as one feature.
   - `sublinear_tf=True` uses `1 + log(tf)` instead of raw term counts, so a word repeated many times does not dominate the score.
2. **Compute similarity.** Cosine similarity compares the resume vector with each job vector. The result is a value between 0 and 1, where higher means more shared vocabulary.
3. **Extract skills.** Each text is scanned against `SKILL_TAXONOMY`. A skill is detected if any of its regular-expression patterns matches the lower-cased text.
4. **Compare and rank.** The matcher takes the set difference and intersection of the job's skills and the resume's skills to produce the matched and missing lists. Jobs are sorted by similarity, highest first.

---

## 7. Skill taxonomy

The taxonomy is the `SKILL_TAXONOMY` dictionary in `src/matcher.py`. Each entry maps a canonical skill name to a list of regular expressions.

| Canonical skill | Example patterns matched |
|---|---|
| Python | `python` |
| SQL | `sql`, `mysql`, `postgres`, `postgresql` |
| Java | `java` (not followed by "script") |
| C++ | `c++` |
| JavaScript | `javascript`, `js` |
| React | `react`, `react.js`, `reactjs` |
| Node.js | `node.js`, `nodejs`, `node` |
| MongoDB | `mongodb`, `mongo` |
| Git | `git`, `github` |
| Docker | `docker` |
| AWS | `aws`, `amazon web services` |
| Spark | `spark`, `pyspark` |
| Airflow | `airflow` |
| ETL | `etl`, `data pipeline` |
| Pandas | `pandas` |
| scikit-learn | `scikit-learn`, `scikit learn`, `sklearn` |
| Machine Learning | `machine learning`, `ml` |
| NLP | `nlp`, `natural language processing` |
| REST APIs | `rest api`, `restful api`, `api`, `apis` |
| Data Modeling | `data modeling`, `data modelling`, `dimensional model` |

### Adding a skill

Add an entry to `SKILL_TAXONOMY`:

```python
"Kubernetes": [r"kubernetes", r"\bk8s\b"],
```

Write patterns in lower case, and use `\b` word boundaries for short terms so they do not match inside other words.

---

## 8. Output reference

`score_jobs()` returns a list of `MatchResult` objects, sorted by similarity. Each object has these fields:

| Field | Type | Meaning |
|---|---|---|
| `job_title` | str | Title from the job record. |
| `company` | str | Company from the job record. |
| `similarity` | float | Cosine similarity, rounded to 4 decimals. |
| `matched_skills` | list[str] | Skills in both the resume and the job, sorted. |
| `missing_skills` | list[str] | Skills in the job but not the resume, sorted. |

### Using it from Python

```python
from src.matcher import score_jobs

resume = open("data/sample_resume.txt", encoding="utf-8").read()
jobs = [{"title": "Data Engineer", "company": "Acme", "description": "Python, SQL and Airflow."}]

for result in score_jobs(resume, jobs):
    print(result.job_title, result.similarity, result.missing_skills)
```

---

## 9. Public functions

| Function | Signature | Description |
|---|---|---|
| `extract_skills` | `(text: str) -> set[str]` | Returns the canonical skills found in a text. |
| `score_jobs` | `(resume: str, jobs: list[dict]) -> list[MatchResult]` | Scores and ranks jobs against a resume. |

---

## 10. Limitations

- **Similarity scores depend on text length.** Short documents produce low cosine values, so use the scores to compare jobs against each other, not as absolute percentages.
- **Pattern matching is simple.** Some patterns are loose and can produce false positives. For example, `react` also matches the start of "reactive", and `node` can match ordinary uses of the word. Tightening these patterns with word boundaries is a good next step.
- **No semantic understanding.** The matcher counts shared words and phrases. It does not recognise that "built REST services" and "developed RESTful APIs" describe the same skill unless the taxonomy covers both.
- **Taxonomy coverage is limited.** Skills outside the 20 in the taxonomy are ignored by the skill-gap report, though they still affect the similarity score.
- **Plain-text input only.** PDF and Word resumes must be converted to text first.

---

## 11. Possible extensions

- Replace TF-IDF with sentence embeddings for better semantic matching.
- Read resumes from PDF or DOCX files.
- Add a web interface for uploading a resume and pasting job descriptions.
- Load the taxonomy from a JSON or YAML file so it can be edited without changing code.
- Weight required skills above "nice to have" skills in the score.
