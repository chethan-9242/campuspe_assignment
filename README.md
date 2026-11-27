# CampusPe AI/ML Internship — Technical Assignment

An end-to-end machine learning system for evaluating candidate–job suitability from unstructured resumes (plain text or PDF) and job descriptions.

## Project Structure

```
campuspe_assignment/
├── app.py                              # FastAPI web UI (PDF upload + plain text + full output display)
├── README.md                           # Project documentation & usage guide
├── data/
│   ├── dataset_raw.csv                 # Raw generated dataset (N=1,845, incl. 45 duplicates)
│   └── dataset_clean.csv               # Audited & deduplicated dataset (N=1,800)
├── figures/                            # 8 EDA & model evaluation visualizations (.png)
├── models/
│   ├── trained_model.pkl               # Serialized FeaturePipeline + MLP Neural Network
│   └── evaluation_summary.json         # Full train/val/test metrics, 5-fold CV, & error cases
├── scripts/
│   ├── 01_dataset_generation.py        # Reproducible dataset synthesis (seed=42)
│   ├── 02_eda_and_visualizations.py    # Data audit, statistical analysis & 5 EDA plots
│   └── 03_model_training_and_evaluation.py # Leakage-free training, tuning, CV & error analysis
├── src/
│   ├── extractor.py                    # NLP parser, skill synonym normalizer, exp/degree extractor
│   ├── features.py                     # Leakage-free TF-IDF + 18 engineered features + scaler
│   ├── models.py                       # Baseline, Logistic+Ridge, MLP (Adam), and GBDT in NumPy/SciPy
│   └── predictor.py                    # Callable `predict(resume, job_description)` -> JSON dict
└── tests/
    └── test_predictor.py               # Automated tests for schema, missing vs. mismatch, & edge cases
```

## Quick Start

### 1. Run Automated Tests
```bash
python3 tests/test_predictor.py
```

### 2. Use the Python Inference Function
```python
from src.predictor import predict

result = predict(resume_text, job_description_text)
# Returns a JSON-serializable dict with:
# - matching_score (0-100)
# - suitability ('Suitable' | 'Partially Suitable' | 'Unsuitable')
# - matched_skills
# - missing_mandatory_requirements
# - experience_and_qualification_assessment
# - information_completeness (missing info vs. confirmed mismatch)
# - prediction_explanation & score_meaning
```

### 3. Launch the Basic Web UI (PDF Upload + Text Entry)
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000` in your browser to upload a PDF resume or paste plain text alongside a job description.

## Score Meaning & Rubric
- **70–100 (Suitable):** Strong alignment with mandatory skills, domain context, and experience/qualification requirements.
- **42–69 (Partially Suitable):** Partial overlap with core requirements; candidate shows transferable skills or minor gaps.
- **0–41 (Unsuitable):** Significant gaps in mandatory skills, domain alignment, or confirmed qualification/experience mismatches.
