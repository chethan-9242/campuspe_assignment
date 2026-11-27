"""
app.py
Basic Web UI (FastAPI + HTML/CSS/JS) for CampusPe Candidate-Job Suitability Evaluator.
Supports:
- PDF resume upload (extracted via pypdf with pdfplumber fallback) OR plain-text resume entry
- Job description text entry (plus sample presets for quick testing)
- Displays Matching Score (0-100), Suitability, Matched Skills, Missing Mandatory Requirements,
  Experience & Qualification Assessment (distinguishing missing info from confirmed mismatches),
  and Prediction Explanation.

Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

import io
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from pypdf import PdfReader
import pdfplumber

from src.predictor import predict

app = FastAPI(title="CampusPe Candidate-Job Suitability Evaluator", version="1.0.0")


class PredictRequest(BaseModel):
    resume: str
    job_description: str


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    text_parts = []
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            t = page.extract_text() or ""
            if t.strip():
                text_parts.append(t)
    except Exception:
        pass

    combined = "\n".join(text_parts).strip()
    if len(combined) >= 30:
        return combined

    # Fallback to pdfplumber for layout-heavy PDFs
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            fallback_parts = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(fallback_parts).strip()
    except Exception:
        return combined


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    try:
        return JSONResponse(content=predict(req.resume, req.job_description))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict_form")
async def api_predict_form(
    job_description: str = Form(...),
    resume_text: str = Form(""),
    resume_pdf: UploadFile = File(None),
):
    final_resume = resume_text.strip()
    if resume_pdf is not None and resume_pdf.filename:
        pdf_bytes = await resume_pdf.read()
        extracted = extract_text_from_pdf_bytes(pdf_bytes)
        if not extracted:
            raise HTTPException(status_code=400, detail="Could not extract text from uploaded PDF.")
        final_resume = extracted

    if not final_resume:
        raise HTTPException(status_code=400, detail="Please upload a PDF resume or enter resume text.")
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Please enter a job description.")

    return JSONResponse(content=predict(final_resume, job_description))


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CampusPe | AI Candidate-Job Suitability Evaluator</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #f4f6f9; color: #1e293b; margin: 0; padding: 24px; }
    .container { max-width: 1050px; margin: 0 auto; background: #fff; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.08); padding: 28px; }
    h1 { margin-top: 0; font-size: 1.5rem; color: #0f172a; }
    .subtitle { color: #64748b; font-size: 0.92rem; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
    @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    label { display: block; font-weight: 600; margin-bottom: 6px; font-size: 0.9rem; }
    textarea { width: 100%; height: 190px; padding: 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-family: inherit; font-size: 0.88rem; box-sizing: border-box; resize: vertical; }
    input[type="file"] { margin-bottom: 10px; font-size: 0.88rem; }
    .actions { margin-top: 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 20px; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 0.92rem; }
    button:hover { background: #1d4ed8; }
    button.secondary { background: #e2e8f0; color: #334155; }
    button.secondary:hover { background: #cbd5e1; }
    .result-box { margin-top: 26px; border-top: 2px solid #e2e8f0; padding-top: 22px; display: none; }
    .score-header { display: flex; align-items: center; gap: 18px; margin-bottom: 16px; flex-wrap: wrap; }
    .score-badge { font-size: 2rem; font-weight: 800; padding: 10px 20px; border-radius: 8px; background: #eff6ff; color: #1d4ed8; }
    .suit-pill { padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.95rem; }
    .suit-Suitable { background: #dcfce7; color: #166534; }
    .suit-Partially { background: #fef3c7; color: #92400e; }
    .suit-Unsuitable { background: #fee2e2; color: #991b1b; }
    .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; margin-bottom: 14px; }
    .card h3 { margin: 0 0 8px 0; font-size: 0.95rem; color: #334155; }
    .chip { display: inline-block; padding: 3px 9px; border-radius: 4px; font-size: 0.82rem; margin: 2px 4px 2px 0; }
    .chip-ok { background: #dcfce7; color: #166534; }
    .chip-miss { background: #fee2e2; color: #991b1b; }
    .warn { color: #b45309; font-size: 0.86rem; margin-top: 4px; }
    .err { color: #b91c1c; font-weight: 600; margin-top: 12px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>CampusPe Candidate–Job Suitability Evaluator</h1>
    <div class="subtitle">Upload a PDF resume or paste plain text alongside a job description to evaluate suitability.</div>

    <form id="evalForm">
      <div class="grid">
        <div>
          <label for="resumePdf">1. Resume (Upload PDF or Paste Text)</label>
          <input type="file" id="resumePdf" name="resume_pdf" accept=".pdf" />
          <textarea id="resumeText" name="resume_text" placeholder="Or paste plain-text resume here..."></textarea>
        </div>
        <div>
          <label for="jdText">2. Job Description (Plain Text)</label>
          <textarea id="jdText" name="job_description" style="height: 226px;" placeholder="Paste job description here..."></textarea>
        </div>
      </div>

      <div class="actions">
        <button type="submit">Evaluate Suitability</button>
        <button type="button" class="secondary" onclick="loadSample()">Load Sample Test Case</button>
      </div>
      <div id="errorMsg" class="err"></div>
    </form>

    <div id="resultBox" class="result-box">
      <div class="score-header">
        <div class="score-badge" id="scoreVal">-- / 100</div>
        <div class="suit-pill" id="suitPill">--</div>
        <div style="font-size:0.86rem; color:#475569;" id="scoreMeaning"></div>
      </div>

      <div class="grid">
        <div class="card">
          <h3>Matched Skills</h3>
          <div id="matchedSkills"></div>
        </div>
        <div class="card">
          <h3>Missing Mandatory Requirements</h3>
          <div id="missingReqs"></div>
        </div>
      </div>

      <div class="card">
        <h3>Experience &amp; Qualification Assessment</h3>
        <div id="expQualAssess"></div>
        <div id="infoWarnings" class="warn"></div>
      </div>

      <div class="card">
        <h3>Prediction Explanation</h3>
        <div id="predExpl" style="font-size:0.9rem; line-height:1.5;"></div>
      </div>
    </div>
  </div>

  <script>
    function loadSample() {
      document.getElementById('resumeText').value =
        "Education: B.Tech in Computer Science\\nTotal Experience: 2 years in Data Science / ML.\\n" +
        "Technical Skills: Python, scikit-learn, pandas, numpy, SQL, Docker, Git.\\n" +
        "Experience Highlights: Built predictive modeling and cross-validation pipelines in production.";
      document.getElementById('jdText').value =
        "Job Title: Machine Learning Engineer\\nMandatory Requirements:\\n" +
        "- 2+ years of relevant industry experience.\\n" +
        "- Education: Bachelor's degree in Computer Science or related field.\\n" +
        "- Strong proficiency in: Python, scikit-learn, pandas, SQL, deep learning.\\n" +
        "Preferred Skills: Docker, MLflow, PyTorch.";
    }

    document.getElementById('evalForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const errEl = document.getElementById('errorMsg');
      errEl.textContent = '';
      const fd = new FormData(e.target);
      try {
        const resp = await fetch('/api/predict_form', { method: 'POST', body: fd });
        const data = await resp.json();
        if (!resp.ok) {
          errEl.textContent = data.detail || 'Evaluation failed.';
          return;
        }
        renderResult(data);
      } catch (err) {
        errEl.textContent = 'Network or server error: ' + err.message;
      }
    });

    function renderResult(d) {
      document.getElementById('resultBox').style.display = 'block';
      document.getElementById('scoreVal').textContent = d.matching_score + ' / 100';
      const pill = document.getElementById('suitPill');
      pill.textContent = d.suitability;
      pill.className = 'suit-pill suit-' + d.suitability.split(' ')[0];
      document.getElementById('scoreMeaning').textContent = d.score_meaning;

      const ms = document.getElementById('matchedSkills');
      ms.innerHTML = d.matched_skills.length
        ? d.matched_skills.map(s => `<span class="chip chip-ok">${s}</span>`).join('')
        : '<em>None detected</em>';

      const mr = document.getElementById('missingReqs');
      mr.innerHTML = d.missing_mandatory_requirements.length
        ? d.missing_mandatory_requirements.map(s => `<span class="chip chip-miss">${s}</span>`).join('')
        : '<span class="chip chip-ok">No missing mandatory requirements</span>';

      const eq = d.experience_and_qualification_assessment;
      document.getElementById('expQualAssess').innerHTML =
        `<div><strong>Experience:</strong> ${eq.experience.status} — ${eq.experience.detail}</div>` +
        `<div style="margin-top:6px;"><strong>Qualification:</strong> ${eq.qualification.status} — ${eq.qualification.detail}</div>`;

      const warns = d.information_completeness.warnings || [];
      document.getElementById('infoWarnings').innerHTML = warns.length
        ? warns.map(w => `<div>⚠ ${w}</div>`).join('') : '';

      document.getElementById('predExpl').textContent = d.prediction_explanation;
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=HTML_PAGE)
