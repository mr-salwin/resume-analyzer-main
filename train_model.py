import os
import pickle
import re
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ── Step 1: Read all DOCX files and extract text ──────────────────
def extract_text(filepath):
    try:
        doc = Document(filepath)
        return " ".join([p.text for p in doc.paragraphs if p.text.strip()])
    except:
        return ""

# ── Step 2: Guess the category from the filename ──────────────────
def guess_category(filename):
    name = filename.lower()
    if any(w in name for w in ["java","fullstack","full stack","developer","software","engineer","python","dotnet",".net","nodejs","angular","react"]):
        return "Software Engineering"
    elif any(w in name for w in ["data","analyst","analytics","bi ","business intel","tableau","power bi","ml","ai ","machine"]):
        return "Data Science"
    elif any(w in name for w in ["pm","project manager","scrum","agile","pmp","delivery manager"]):
        return "Project Management"
    elif any(w in name for w in ["hr","human resource","recruiter","talent","payroll"]):
        return "Human Resources"
    elif any(w in name for w in ["health","pharma","nurse","doctor","medical","clinical"]):
        return "Healthcare"
    elif any(w in name for w in ["finance","account","banking","ca ","cfa","audit","tax"]):
        return "Finance"
    elif any(w in name for w in ["marketing","digital","seo","content","brand","social media"]):
        return "Marketing"
    elif any(w in name for w in ["sales","business dev","bde","bdm","presales"]):
        return "Sales"
    elif any(w in name for w in ["bsa","business analyst","ba-","ba ","functional"]):
        return "Business Analysis"
    elif any(w in name for w in ["design","ui","ux","graphic","creative"]):
        return "Design"
    else:
        return "General"

# ── Step 3: Load all resumes ──────────────────────────────────────
resumes_folder = "Resumes"
texts = []
labels = []

print("Reading resumes...")
for filename in os.listdir(resumes_folder):
    if filename.endswith(".docx") or filename.endswith(".doc"):
        filepath = os.path.join(resumes_folder, filename)
        text = extract_text(filepath)
        category = guess_category(filename)
        if text.strip():
            texts.append(text)
            labels.append(category)
            print(f"  {filename[:50]} → {category}")

print(f"\nTotal resumes loaded: {len(texts)}")

# Show category counts
from collections import Counter
print("\nCategory breakdown:")
for cat, count in sorted(Counter(labels).items()):
    print(f"  {cat}: {count} resumes")

# ── Step 4: Train the model ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
    if min(Counter(labels).values()) > 1 else None
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )),
    ("clf", LogisticRegression(
        max_iter=1000, C=5.0, solver="lbfgs", random_state=42
    )),
])

print("\nTraining model on real resumes...")
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2%}")
print(classification_report(y_test, y_pred))

# ── Step 5: Save the model ────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open("models/resume_classifier.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("\nModel saved to models/resume_classifier.pkl")
print("Done! Now restart the server.")