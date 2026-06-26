"""
NLP Utilities for Resume Analysis
Handles text extraction, entity recognition, skill mining, and preprocessing.
"""

import re
import string
from typing import Optional
from docx import Document
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

# ── Ensure NLTK data ──────────────────────────────────────────────────────────
for pkg in ["punkt", "stopwords", "averaged_perceptron_tagger", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))

# ── Skill taxonomy ─────────────────────────────────────────────────────────────
TECH_SKILLS = {
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "swift", "kotlin", "r", "scala", "php", "ruby", "perl", "bash",
    "shell", "sql", "html", "css", "sass", "less", "dart", "matlab",
    # Frameworks / Libraries
    "react", "angular", "vue", "node.js", "next.js", "nuxt", "django", "flask",
    "fastapi", "spring", "spring boot", "express", "rails", "laravel", "asp.net",
    "tensorflow", "pytorch", "keras", "scikit-learn", "pandas", "numpy", "scipy",
    "opencv", "nltk", "spacy", "hugging face", "transformers",
    # Cloud & DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "ci/cd", "github actions", "gitlab", "helm", "prometheus",
    "grafana", "nginx", "apache", "linux", "unix",
    # Databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra",
    "sqlite", "dynamodb", "oracle", "sql server", "bigquery", "snowflake",
    # Data / ML
    "machine learning", "deep learning", "nlp", "computer vision", "neural network",
    "reinforcement learning", "data science", "data engineering", "spark",
    "hadoop", "kafka", "airflow", "dbt", "tableau", "power bi", "looker",
    "excel", "r shiny", "streamlit", "plotly", "matplotlib", "seaborn",
    # Security
    "penetration testing", "ethical hacking", "siem", "soc", "burp suite",
    "metasploit", "kali linux", "owasp", "cryptography", "oauth", "jwt",
    # Other
    "git", "rest api", "graphql", "grpc", "microservices", "agile", "scrum",
    "jira", "confluence", "figma", "photoshop", "android", "ios", "flutter",
}

# ── Education keywords ─────────────────────────────────────────────────────────
DEGREE_PATTERNS = [
    r'\b(Bachelor(?:\'s)?|B\.?S\.?|B\.?E\.?|B\.?Tech\.?|B\.?Sc\.?|B\.?A\.?|B\.?Com\.?)\b',
    r'\b(Master(?:\'s)?|M\.?S\.?|M\.?E\.?|M\.?Tech\.?|M\.?Sc\.?|M\.?B\.?A\.?|M\.?A\.?)\b',
    r'\b(Ph\.?D\.?|Doctorate|Doctor of)\b',
    r'\b(Associate(?:\'s)?|A\.?S\.?|A\.?A\.?)\b',
    r'\b(Diploma|Certificate|Certification)\b',
    r'\b(High School|Secondary|HSC|SSC|GED)\b',
]

EDUCATION_KEYWORDS = {
    "university", "college", "institute", "school", "academy", "polytechnic",
    "degree", "bachelor", "master", "phd", "doctorate", "diploma", "certification",
    "major", "minor", "gpa", "cgpa", "graduated", "graduate", "undergraduate",
}


# ─────────────────────────────────────────────────────────────────────────────
# Text Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_text_from_docx(file_path: str) -> str:
    """Extract all text from a .docx file."""
    doc = Document(file_path)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    
    # Also extract from tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text = cell.text.strip()
                if text and text not in paragraphs:
                    paragraphs.append(text)
    
    return "\n".join(paragraphs)


def extract_text_from_bytes(content: bytes) -> str:
    """Extract text from DOCX bytes (in-memory)."""
    import io
    from docx import Document
    doc = Document(io.BytesIO(content))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text = cell.text.strip()
                if text and text not in paragraphs:
                    paragraphs.append(text)
    return "\n".join(paragraphs)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Clean and normalize resume text for ML pipeline."""
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'\S+@\S+', '', text)                # remove emails
    text = re.sub(r'\b\d{10,}\b', '', text)            # remove long numbers
    text = re.sub(r'[^\w\s\+\#\-\.]', ' ', text)       # keep useful chars
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Entity Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_email(text: str) -> Optional[str]:
    pattern = r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}'
    matches = re.findall(pattern, text)
    return matches[0] if matches else None


def extract_phone(text: str) -> Optional[str]:
    patterns = [
        r'(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
        r'\+?\d[\d\s\-\(\)]{9,14}\d',
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            phone = re.sub(r'[\s\-\(\)]', '', matches[0])
            if 10 <= len(phone) <= 15:
                return matches[0].strip()
    return None


def extract_name(text: str) -> Optional[str]:
    """
    Heuristic: the name is typically in the first 1-3 lines,
    on its own line, in title case, and not a section header.
    """
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    skip_keywords = {
        "resume", "curriculum", "vitae", "cv", "profile", "summary",
        "objective", "contact", "personal", "information", "details",
    }
    
    for line in lines[:5]:
        if len(line) < 3 or len(line) > 60:
            continue
        lower = line.lower()
        if any(kw in lower for kw in skip_keywords):
            continue
        if re.search(r'[@\d|/\\]', line):
            continue
        # Must look like a name: mostly letters, spaces, hyphens, apostrophes
        if re.match(r"^[A-Za-z][A-Za-z\s'\-\.]{1,50}$", line):
            words = line.split()
            # 2-4 words, each capitalised
            if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w):
                return line
    return None


def extract_linkedin(text: str) -> Optional[str]:
    pattern = r'(?:linkedin\.com/in/|linkedin:?\s*)([a-zA-Z0-9\-]+)'
    match = re.search(pattern, text, re.IGNORECASE)
    return f"linkedin.com/in/{match.group(1)}" if match else None


def extract_github(text: str) -> Optional[str]:
    pattern = r'(?:github\.com/)([a-zA-Z0-9\-]+)'
    match = re.search(pattern, text, re.IGNORECASE)
    return f"github.com/{match.group(1)}" if match else None


# ─────────────────────────────────────────────────────────────────────────────
# Skills Extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_skills(text: str) -> list[str]:
    """Match skills from a curated taxonomy against resume text."""
    text_lower = text.lower()
    found = set()
    for skill in TECH_SKILLS:
        # Word-boundary aware match
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.add(skill)
    return sorted(found)


# ─────────────────────────────────────────────────────────────────────────────
# Experience
# ─────────────────────────────────────────────────────────────────────────────

def extract_years_of_experience(text: str) -> dict:
    """
    Estimate experience from explicit mentions and date ranges.
    Returns {'mentioned': X, 'calculated': Y, 'estimate': Z}
    """
    result = {"mentioned": None, "calculated": None, "estimate": None}
    
    # Explicit mention: "5 years of experience", "3+ years"
    explicit = re.findall(
        r'(\d+\.?\d*)\+?\s*(?:years?|yrs?)[\s\w]{0,20}(?:experience|exp)',
        text, re.IGNORECASE
    )
    if explicit:
        result["mentioned"] = float(max(explicit, key=lambda x: float(x)))
    
    # Date ranges: "Jan 2018 – Mar 2022", "2019 - 2023", "2020 – Present"
    import datetime
    current_year = datetime.datetime.now().year
    
    year_pairs = re.findall(
        r'((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+)?'
        r'((?:19|20)\d{2})\s*[-–—to]+\s*'
        r'((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+)?'
        r'((?:19|20)\d{2}|[Pp]resent|[Cc]urrent)',
        text
    )
    
    total_months = 0
    for _, start_yr, _, end_yr in year_pairs:
        start = int(start_yr)
        end = current_year if end_yr.lower() in ("present", "current") else int(end_yr)
        if 1990 <= start <= current_year and start <= end:
            total_months += (end - start) * 12
    
    if total_months > 0:
        result["calculated"] = round(total_months / 12, 1)
    
    # Best estimate
    estimates = [v for v in [result["mentioned"], result["calculated"]] if v]
    result["estimate"] = max(estimates) if estimates else None
    
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Education
# ─────────────────────────────────────────────────────────────────────────────

def extract_education(text: str) -> list[dict]:
    """Extract degree, institution, year from text."""
    education = []
    sentences = sent_tokenize(text)
    
    for sentence in sentences:
        lower = sentence.lower()
        
        # Check if sentence contains education keywords
        if not any(kw in lower for kw in EDUCATION_KEYWORDS):
            continue
        
        entry = {}
        
        # Degree
        for pattern in DEGREE_PATTERNS:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match:
                entry["degree"] = match.group(0).strip()
                break
        
        # Institution (heuristic: words before/after university/college/institute)
        inst_match = re.search(
            r'([A-Z][A-Za-z\s&,\.\']+(?:University|College|Institute|School|Academy))',
            sentence
        )
        if inst_match:
            entry["institution"] = inst_match.group(1).strip()
        
        # Year
        years = re.findall(r'\b((?:19|20)\d{2})\b', sentence)
        if years:
            entry["year"] = years[-1]
        
        # Field of study
        field_match = re.search(
            r'(?:in|of)\s+([A-Z][A-Za-z\s]+?)(?:\s+from|\s+at|\s+,|\s*\(|$)',
            sentence
        )
        if field_match:
            field = field_match.group(1).strip()
            if len(field) < 60:
                entry["field"] = field
        
        if entry:
            education.append(entry)
    
    return education


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def extract_summary(text: str, max_sentences: int = 3) -> Optional[str]:
    """
    Extract professional summary / objective.
    Looks for section header then grabs next few sentences.
    """
    pattern = r'(?:summary|profile|objective|about me|professional summary)[:\s\n]+'
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        snippet = text[match.end():match.end() + 800]
        sentences = sent_tokenize(snippet)
        relevant = [s.strip() for s in sentences if len(s.strip()) > 30][:max_sentences]
        if relevant:
            return " ".join(relevant)
    
    # Fall back: first substantial paragraph
    paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 80]
    if paragraphs:
        return paragraphs[0][:300]
    return None


def compute_keyword_score(text: str, role_keywords: list[str]) -> float:
    """Compute a simple keyword match score [0,1]."""
    text_lower = text.lower()
    matched = sum(1 for kw in role_keywords if kw.lower() in text_lower)
    return round(matched / max(len(role_keywords), 1), 3)
