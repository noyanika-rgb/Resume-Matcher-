import streamlit as st
import nltk
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('stopwords')

st.set_page_config(page_title="Resume Matcher", layout="wide")

# ---------------- UI ---------------- #
st.title("AI Resume Matcher")
st.markdown("### Compare Resume with Job Description")

st.sidebar.header("Options")
uploaded_file = st.sidebar.file_uploader("Upload Resume (PDF/TXT)", type=["pdf", "txt"])

# ---------------- FUNCTIONS ---------------- #

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def get_match_score(resume, job_desc):
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([resume, job_desc])
    similarity = cosine_similarity(vectors[0], vectors[1])
    return similarity[0][0] * 100

def get_keywords(resume, job_desc):
    resume_words = set(resume.lower().split())
    job_words = set(job_desc.lower().split())
    return resume_words.intersection(job_words)

def extract_skills(text):
    skills = ["python", "machine learning", "deep learning", "nlp",
              "data analysis", "sql", "tensorflow", "pandas"]
    found = []
    for skill in skills:
        if skill in text.lower():
            found.append(skill)
    return found

# ---------------- INPUT ---------------- #

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Resume")
    if uploaded_file is not None:
        if uploaded_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(uploaded_file)
        else:
            resume_text = uploaded_file.read().decode("utf-8")
        st.text_area("Extracted Resume Text", resume_text, height=300)
    else:
        resume_text = st.text_area("Paste Resume Text", height=300)

with col2:
    st.subheader("💼 Job Description")
    job_desc = st.text_area("Paste Job Description", height=300)

# ---------------- PROCESS ---------------- #

if st.button("🚀 Analyze Resume"):

    if resume_text.strip() == "" or job_desc.strip() == "":
        st.warning("Please provide both Resume and Job Description")

    else:
        score = get_match_score(resume_text, job_desc)
        keywords = get_keywords(resume_text, job_desc)
        skills = extract_skills(resume_text)

        st.subheader("📊 Match Score")
        st.progress(int(score))
        st.success(f"{score:.2f}% Match")

        st.subheader("Matching Keywords")
        st.write(list(keywords))

        st.subheader("streSkills Found in Resume")
        st.write(skills)