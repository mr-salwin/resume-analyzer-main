#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Resume Analyzer — Setup & Launch Script
# ─────────────────────────────────────────────────────────────────────────────
set -e

echo "======================================"
echo "  Resume Analyzer API — Setup"
echo "======================================"

# Install dependencies
echo "[1/4] Installing Python dependencies..."
pip install -r requirements.txt -q

# Download NLTK data
echo "[2/4] Downloading NLTK data..."
python3 -c "
import nltk
for pkg in ['punkt','punkt_tab','stopwords','averaged_perceptron_tagger']:
    nltk.download(pkg, quiet=True)
print('  NLTK data ready.')
"

# Train model if not present
echo "[3/4] Checking ML model..."
if [ ! -f "models/resume_classifier.pkl" ]; then
    echo "  Training model (first run)..."
    python3 train_model.py
else
    echo "  Model already trained at models/resume_classifier.pkl"
fi

# Generate sample resume
echo "[4/4] Generating sample resume..."
python3 create_sample_resume.py

echo ""
echo "======================================"
echo "  Starting FastAPI server on :8000"
echo "======================================"
echo ""
echo "  Frontend:  http://localhost:8000"
echo "  Swagger:   http://localhost:8000/docs"
echo "  ReDoc:     http://localhost:8000/redoc"
echo "  Health:    http://localhost:8000/api/v1/health"
echo ""
echo "  Test via curl:"
echo "  curl -X POST http://localhost:8000/api/v1/analyze \\"
echo "       -F 'file=@data/sample_resume_data_scientist.docx'"
echo ""

uvicorn main:app --host 0.0.0.0 --port 8000 --reload
