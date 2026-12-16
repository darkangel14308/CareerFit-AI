# CareerFit AI – Intelligent Resume Analyzer & Skill Gap Predictor

A local, explainable undergraduate AI project built with Python and Streamlit. It extracts text from PDF/DOCX/TXT resumes, detects skills using spaCy PhraseMatcher, compares resume/job text using TF-IDF and cosine similarity, highlights skill gaps, creates a learning roadmap, stores minimal history in SQLite, and exports PDF/CSV reports.

> **Important:** Compatibility is an educational estimate, not a probability of hiring or a commercial ATS score. The tool must not be used as an automated hiring decision system.

## Features
- PDF, DOCX and TXT extraction (8 MB limit); scanned PDFs require OCR and are reported as unreadable.
- Built-in synthetic resume samples (31 files) and job-description samples (15 files), including the seven requested core roles.
- Text normalization, tokenization, stop-word filtering and lemmatization when a spaCy model is installed. Technical tokens such as C++, C#, .NET, Node.js and CI/CD are normalized and preserved.
- Extensible categorized skill dictionary with 227 canonical skills, aliases and multiword matching.
- TF-IDF unigram/bigram features and cosine similarity.
- Required-skill coverage, matched/missing/preferred/additional skills, category coverage and compatibility category.
- Prioritized gap suggestions and a configurable 30-day style learning sequence.
- Multiple-job comparison, Plotly charts, optional SQLite history, PDF/CSV reports.
- Pytest unit tests and a small manually labeled demonstration evaluation set.

## Installation (Windows)
Use Python 3.11 or 3.12 in a virtual environment.

```powershell
cd CareerFit-AI
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m streamlit run app.py
```

If the spaCy model is unavailable, the app falls back to a blank English tokenizer. For full lemmatization install `en_core_web_sm`. Core analysis does not call paid APIs. Initial package/model installation requires internet; after installation the app processes documents locally.

Run tests:

```powershell
python -m pytest tests/ -v
```

## Project structure

```text
CareerFit-AI/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── pages/                 # 7 Streamlit pages
├── core/                  # extraction, NLP, skills, matching, gaps, reports
├── database/db_manager.py # local SQLite history
├── data/                  # skills, resources, samples, evaluation CSV
├── assets/                # optional custom styling assets
├── tests/                 # pytest suite
└── docs/                  # architecture, algorithms, testing, viva
```

## Matching calculation
`overall = 0.40 * text_similarity_percent + 0.60 * required_skill_match_percent`

`required_skill_match = matched_required_skills / total_detected_required_skills * 100`

Text similarity is cosine similarity between two TF-IDF vectors. TF-IDF uses unigrams and bigrams. If no required skills are detected, the score is handled conservatively rather than dividing by zero. Categories: 80–100 Excellent, 60–79 Good, 40–59 Moderate, 0–39 Low.

## Data and evaluation
Sample resume text is synthetic. Job descriptions are demonstration examples, not live vacancies. `evaluation_dataset.csv` contains manually reviewable skill labels. The AI Evaluation page calculates precision, recall, F1 and a confusion matrix from this dataset at runtime. The small set is not representative; do not report its metrics as general model accuracy. Matching relevance needs a larger, independently human-labeled resume/job dataset and held-out test split.

## Privacy and security
- Uploaded files are parsed in memory and are not written to disk by the app.
- History stores job title, date, scores and skill-name summaries only; it does not store full resume text.
- SQLite operations use parameterized queries.
- The app validates extension and size and does not execute uploaded content.
- Avoid uploading documents without permission. No protected personal characteristics are used in scoring.

## Limitations
- Skill matching is dictionary/phrase based and depends on the coverage of `data/skills.json`.
- spaCy PhraseMatcher does not infer skills from context or prove proficiency.
- TF-IDF is lexical rather than semantic.
- Preferred/required classification is based on explicit wording and line structure; ambiguous descriptions may be classified imperfectly.
- Scanned PDF OCR is not included.
- Learning durations and exercises are estimates, not personalized professional instruction.

## Suggested academic extensions
Expand the skill ontology, collect anonymized and consented examples, double-label evaluation data, measure inter-annotator agreement, compare against keyword baselines, and report ranking metrics on a held-out relevance dataset.
