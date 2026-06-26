# Resume Analyzer API

AI-powered resume screening system built with **FastAPI**, **scikit-learn**, and **NLTK**. Upload DOCX resumes and receive structured JSON back — contact info, technical skills, education, work experience, and a machine-learning predicted job role.

---

## Project Structure

```
resume_analyzer/
├── main.py                  # FastAPI application & all REST endpoints
├── train_model.py           # ML model training (TF-IDF + Logistic Regression)
├── create_sample_resume.py  # Generates a sample .docx resume for testing
├── start.sh                 # One-command setup + launch script
├── requirements.txt
├── models/
│   └── resume_classifier.pkl    # Trained model (Pickle)
├── data/
│   └── sample_resume_data_scientist.docx
├── utils/
│   └── nlp_utils.py         # NLP: extraction, preprocessing, skill mining
└── frontend/
    └── index.html           # Lightweight HTML/CSS/JS frontend
```

---

## Quick Start

```bash
chmod +x start.sh
./start.sh
```

Then open:
- **Frontend:** http://localhost:8000
- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## REST API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/analyze` | Full resume analysis — all fields + ML prediction |
| `POST` | `/api/v1/predict-role` | ML role prediction with confidence scores |
| `POST` | `/api/v1/extract-skills` | Extract technical skills only |
| `POST` | `/api/v1/extract-text` | Raw text extraction from DOCX |
| `GET`  | `/api/v1/health` | API health + model status |
| `GET`  | `/api/v1/roles` | List of supported job roles |
| `GET`  | `/docs` | Swagger UI |

All file endpoints accept `multipart/form-data` with a `file` field.

---

## Example Usage

### Full Analysis
```bash
curl -X POST http://localhost:8000/api/v1/analyze \
     -F "file=@data/sample_resume_data_scientist.docx"
```

### Response (abbreviated)
```json
{
  "request_id": "b5b9325e-...",
  "processing_time_ms": 82.0,
  "filename": "sample_resume_data_scientist.docx",
  "word_count": 253,
  "contact": {
    "name": "Alex Johnson",
    "email": "alex.johnson@email.com",
    "phone": "+1 (415) 555-0192",
    "linkedin": "linkedin.com/in/alexjohnson",
    "github": "github.com/alexjohnson"
  },
  "professional_summary": "Experienced Data Scientist with 5 years...",
  "skills": ["aws", "docker", "kubernetes", "machine learning", "python", "pytorch", ...],
  "experience": {
    "mentioned_years": 5.0,
    "calculated_years": 6.0,
    "estimated_years": 6.0
  },
  "education": [{"degree": "Master", "institution": "Stanford University", "year": "2019"}],
  "role_prediction": {
    "predicted_role": "Data Science",
    "confidence": 0.7483,
    "top_predictions": [
      {"role": "Data Science", "confidence": 0.7483},
      {"role": "Software Engineering", "confidence": 0.0677}
    ]
  }
}
```

### Predict Role Only
```bash
curl -X POST http://localhost:8000/api/v1/predict-role \
     -F "file=@resume.docx"
```

### Extract Skills
```bash
curl -X POST http://localhost:8000/api/v1/extract-skills \
     -F "file=@resume.docx"
```

---

## Machine Learning Model

- **Algorithm:** TF-IDF Vectoriser + Logistic Regression (scikit-learn Pipeline)
- **Training data:** Curated skill taxonomy per role (mirrors Kaggle Resume Dataset categories)
- **Supported roles (10):**
  - Cloud Computing, Cybersecurity, Data Science, Finance & Accounting
  - Healthcare, Human Resources, Marketing, Project Management
  - Software Engineering, Web Development
- **Model file:** `models/resume_classifier.pkl` (Pickle format)
- **Retrain:** `python3 train_model.py`

---

## NLP Capabilities

| Feature | Approach |
|---------|----------|
| Name extraction | Heuristic: first title-case line in resume |
| Email / Phone | Regex patterns |
| LinkedIn / GitHub | URL pattern matching |
| Skills | Curated taxonomy with 100+ skills (regex word-boundary match) |
| Experience years | Regex on explicit mentions + date range calculation |
| Education | Degree pattern + institution name heuristics |
| Professional summary | Section header detection + sentence extraction |
| Text preprocessing | Lowercasing, URL/email stripping, punctuation normalisation |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| API Framework | FastAPI + Uvicorn |
| ML Model | scikit-learn (TF-IDF + Logistic Regression) |
| Model Serialisation | Python `pickle` |
| NLP | NLTK, regex |
| DOCX Parsing | python-docx |
| Frontend | HTML + CSS + Vanilla JavaScript |
| API Docs | FastAPI Swagger UI + ReDoc |
