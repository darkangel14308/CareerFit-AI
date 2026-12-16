"""CareerFit AI - single-file resume analyzer and skill-gap predictor.
Run with: python -m streamlit run careerfit_ai.py
"""

import io
import re
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from docx import Document
except ImportError:
    Document = None

try:
    import spacy
    try:
        NLP = spacy.load("en_core_web_sm")
    except OSError:
        NLP = None
except ImportError:
    NLP = None

st.set_page_config(page_title="CareerFit AI", page_icon="🎯", layout="wide")

SKILLS = {
    "Programming": ["python", "java", "c++", "c#", "javascript", "typescript", "php", "go", "r", "sql"],
    "AI & Data": ["machine learning", "deep learning", "artificial intelligence", "nlp", "natural language processing", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "data analysis", "data visualization", "power bi", "tableau", "statistics", "computer vision"],
    "Web Development": ["html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi", ".net", "bootstrap", "rest api"],
    "Databases": ["mysql", "postgresql", "mongodb", "sqlite", "oracle", "redis", "database design"],
    "Cloud & DevOps": ["aws", "azure", "google cloud", "docker", "kubernetes", "git", "github", "gitlab", "jenkins", "ci/cd", "linux", "terraform"],
    "Cybersecurity & Networking": ["cybersecurity", "network security", "penetration testing", "ethical hacking", "wireshark", "firewalls", "tcp/ip", "networking", "cryptography", "incident response"],
    "Professional": ["communication", "teamwork", "problem solving", "leadership", "project management", "time management", "critical thinking", "agile", "scrum"]
}

ALIASES = {"js": "javascript", "postgres": "postgresql", "ml": "machine learning", "ai": "artificial intelligence", "reactjs": "react", "nodejs": "node.js"}
SAMPLE_JOBS = {
    "Python Developer": "We need a Python Developer with Python, Django, Flask, REST API, SQL, Git, problem solving and communication skills.",
    "Data Scientist": "Looking for a Data Scientist skilled in Python, machine learning, statistics, pandas, numpy, SQL, data visualization and scikit-learn.",
    "AI/ML Engineer": "AI/ML Engineer with Python, artificial intelligence, machine learning, deep learning, TensorFlow, PyTorch, NLP and Git experience.",
    "Web Developer": "Web Developer with HTML, CSS, JavaScript, React, Node.js, REST API, Git and communication skills.",
    "Cybersecurity Analyst": "Cybersecurity Analyst with cybersecurity, network security, Linux, penetration testing, incident response and networking knowledge.",
    "Software Engineer": "Software Engineer proficient in Python, Java, SQL, Git, data structures, problem solving, teamwork and REST API development."
}

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#081526 0%,#10243a 100%); color:#f3f7fb}
[data-testid="stMetric"] {background:#142b40;padding:16px;border:1px solid #24506a;border-radius:12px}
.stButton>button {background:#10b981;color:white;border:0;border-radius:8px;font-weight:600}
section[data-testid="stSidebar"] {background:#0b1b2b}
</style>
""", unsafe_allow_html=True)


def extract_text(uploaded_file):
    """Extract text from TXT, PDF or DOCX uploaded file."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        if fitz is None:
            raise ValueError("Install PyMuPDF: python -m pip install PyMuPDF")
        doc = fitz.open(stream=raw, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)
    if name.endswith(".docx"):
        if Document is None:
            raise ValueError("Install python-docx: python -m pip install python-docx")
        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Unsupported file. Upload PDF, DOCX or TXT.")


def preprocess(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#./\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if NLP and text:
        doc = NLP(text[:100000])
        words = [t.lemma_ for t in doc if not t.is_stop and not t.is_punct and t.text.strip()]
        return " ".join(words)
    return text


def extract_skills(text):
    text_low = text.lower()
    for alias, canonical in ALIASES.items():
        text_low = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, text_low)
    found = {}
    for category, skills in SKILLS.items():
        matches = []
        for skill in skills:
            pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
            if re.search(pattern, text_low):
                matches.append(skill)
        if matches:
            found[category] = sorted(set(matches))
    return found


def flatten_skills(grouped):
    return sorted({skill for values in grouped.values() for skill in values})


def analyze(resume, job):
    if not resume.strip() or not job.strip():
        raise ValueError("Both resume text and job description are required.")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform([preprocess(resume), preprocess(job)])
    similarity = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100)

    resume_groups = extract_skills(resume)
    job_groups = extract_skills(job)
    resume_skills = set(flatten_skills(resume_groups))
    job_skills = set(flatten_skills(job_groups))
    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    additional = sorted(resume_skills - job_skills)
    skill_match = (len(matched) / len(job_skills) * 100) if job_skills else 0.0
    overall = 0.40 * similarity + 0.60 * skill_match
    category = "Excellent Match" if overall >= 80 else "Good Match" if overall >= 60 else "Moderate Match" if overall >= 40 else "Low Match"
    return {"similarity": similarity, "skill_match": skill_match, "overall": overall,
            "category": category, "matched": matched, "missing": missing,
            "additional": additional, "resume_groups": resume_groups,
            "job_groups": job_groups, "job_skill_count": len(job_skills)}


def make_pdf(result, job_title):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except ImportError:
        return None
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    y = 800
    lines = ["CareerFit AI - Resume Analysis Report", f"Job: {job_title}",
             f"Date: {datetime.now():%Y-%m-%d %H:%M}",
             f"Overall compatibility: {result['overall']:.2f}% ({result['category']})",
             f"Text similarity: {result['similarity']:.2f}%",
             f"Required skill match: {result['skill_match']:.2f}%",
             "", "Matched skills: " + (", ".join(result['matched']) or "None"),
             "Missing skills: " + (", ".join(result['missing']) or "None"),
             "Additional skills: " + (", ".join(result['additional']) or "None"),
             "", "Note: This is an educational estimate, not a probability of hiring."]
    for line in lines:
        if y < 55:
            pdf.showPage(); y = 800
        pdf.drawString(45, y, line[:110]); y -= 24
    pdf.save(); buffer.seek(0)
    return buffer


st.sidebar.title("🎯 CareerFit AI")
st.sidebar.caption("Intelligent Resume Analyzer")
page = st.sidebar.radio("Navigation", ["Home", "Resume Analyzer", "About Project"])
st.sidebar.markdown("---")
st.sidebar.caption("Your resume is processed locally in this application. Avoid uploading documents you do not have permission to use.")

if page == "Home":
    st.title("🎯 CareerFit AI")
    st.subheader("Intelligent Resume Analyzer & Skill Gap Predictor")
    st.write("Understand how your resume aligns with a job description, discover missing skills, and plan your next learning steps.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Matching engine", "TF-IDF + Cosine")
    c2.metric("Skill categories", len(SKILLS))
    c3.metric("External API", "Not required")
    st.markdown("### What you can do")
    st.write("- Upload PDF, DOCX or TXT resumes.\n- Compare your resume with a job description.\n- View matched, missing and additional skills.\n- Receive practical learning recommendations.\n- Download a PDF or CSV report.")
    st.info("Select **Resume Analyzer** from the sidebar to begin.")

elif page == "Resume Analyzer":
    st.title("📄 Resume Analyzer")
    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
        resume_text = ""
        if uploaded:
            try:
                resume_text = extract_text(uploaded)
                st.success(f"Extracted {len(resume_text)} characters.")
                with st.expander("View extracted resume text"):
                    st.text_area("Resume text", resume_text, height=180)
            except Exception as exc:
                st.error(str(exc))
        pasted_resume = st.text_area("Or paste resume text", height=140, placeholder="Paste your resume text here...")
        if pasted_resume.strip():
            resume_text = pasted_resume
    with right:
        job_title = st.selectbox("Choose a sample job or enter your own", ["Custom Job"] + list(SAMPLE_JOBS.keys()))
        default_job = SAMPLE_JOBS.get(job_title, "")
        job_text = st.text_area("Job description", value=default_job, height=300, placeholder="Paste the complete job description...")
    if st.button("Analyze Resume", type="primary", use_container_width=True):
        try:
            result = analyze(resume_text, job_text)
            st.session_state["careerfit_result"] = result
            st.session_state["careerfit_job"] = job_title
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get("careerfit_result")
    if result:
        st.markdown("---")
        st.subheader("Analysis Results")
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall compatibility", f"{result['overall']:.1f}%", result["category"])
        m2.metric("Text similarity", f"{result['similarity']:.1f}%")
        m3.metric("Required skill match", f"{result['skill_match']:.1f}%")
        st.caption("Formula: 40% textual similarity + 60% required skill match. This score is an educational estimate, not a hiring probability.")
        chart_data = pd.DataFrame({"Skill status": ["Matched", "Missing"], "Count": [len(result["matched"]), len(result["missing"])]})
        chart_col, details_col = st.columns([1, 1])
        with chart_col:
            st.plotly_chart(px.pie(chart_data, names="Skill status", values="Count", hole=0.55, title="Required Skills Coverage"), use_container_width=True)
        with details_col:
            st.markdown("**Matched skills**")
            st.write(", ".join(result["matched"]) or "No matching skills detected.")
            st.markdown("**Missing skills**")
            st.write(", ".join(result["missing"]) or "No missing skills detected.")
            st.markdown("**Additional resume skills**")
            st.write(", ".join(result["additional"]) or "None detected.")
        st.markdown("### Career improvement recommendations")
        if result["missing"]:
            for skill in result["missing"]:
                st.write(f"- Learn or strengthen **{skill}**. Add it to your resume only after you have genuinely developed the skill.")
        else:
            st.success("All skills detected in this job description were also found in your resume.")
        st.write("- Tailor your professional summary to the role using accurate information.")
        st.write("- Add relevant academic or personal projects and explain your actual contribution.")
        st.write("- Include measurable outcomes where you can support them with evidence.")
        st.write("- Use clear section headings and consistent formatting.")
        csv_df = pd.DataFrame([{"Job": st.session_state.get("careerfit_job", job_title),
                                "Overall compatibility": round(result["overall"], 2),
                                "Text similarity": round(result["similarity"], 2),
                                "Skill match": round(result["skill_match"], 2),
                                "Matched skills": ", ".join(result["matched"]),
                                "Missing skills": ", ".join(result["missing"]),
                                "Additional skills": ", ".join(result["additional"])}])
        d1, d2 = st.columns(2)
        d1.download_button("Download CSV report", csv_df.to_csv(index=False).encode("utf-8"), "careerfit_report.csv", "text/csv", use_container_width=True)
        pdf_file = make_pdf(result, st.session_state.get("careerfit_job", job_title))
        if pdf_file:
            d2.download_button("Download PDF report", pdf_file, "careerfit_report.pdf", "application/pdf", use_container_width=True)
        else:
            d2.info("Install reportlab to enable PDF reports: python -m pip install reportlab")

else:
    st.title("ℹ️ About CareerFit AI")
    st.write("CareerFit AI is an educational career-guidance application. It uses TF-IDF vectorization and cosine similarity to compare resume text with a job description, and a phrase-based skill dictionary to identify skill overlap.")
    st.markdown("### Algorithms")
    st.write("**TF-IDF:** Converts text into numerical features based on term frequency and inverse document frequency.\n\n**Cosine similarity:** Measures the similarity between resume and job-description vectors.\n\n**Skill gap analysis:** Compares detected resume skills with skills detected in the job description.")
    st.markdown("### Limitations")
    st.write("- Skill extraction uses a maintained dictionary and may miss skills expressed in unusual ways.\n- Resume formatting and document extraction can affect results.\n- Similarity scores do not predict hiring outcomes.\n- This tool does not replace human career advice or commercial applicant-tracking systems.")
    st.markdown("### Technology")
    st.write("Python · Streamlit · spaCy (optional lemmatization) · Scikit-learn · Pandas · Plotly · PyMuPDF · python-docx")
