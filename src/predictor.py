"""
src/predictor.py
Production inference module exposing `predict(resume, job_description)` -> dict.
Returns a JSON-serializable dictionary with matching score (0-100), suitability label,
matched skills, missing mandatory requirements, experience & qualification assessment
(explicitly distinguishing missing information from confirmed mismatches), and explanation.
"""

import os
import pickle
from typing import Dict, Any
import numpy as np

from src.models import CLASS_NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "trained_model.pkl")

_MODEL_CACHE = None


def _load_artifact(model_path: str = DEFAULT_MODEL_PATH):
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Trained model artifact not found at {model_path}. "
                "Run scripts/03_model_training_and_evaluation.py first."
            )
        with open(model_path, "rb") as f:
            _MODEL_CACHE = pickle.load(f)
    return _MODEL_CACHE


def _score_meaning(score: float) -> str:
    if score >= 70.0:
        return (
            "70-100 (Suitable): Strong alignment with mandatory skills, domain context, "
            "and experience/qualification requirements."
        )
    if score >= 42.0:
        return (
            "42-69 (Partially Suitable): Partial overlap with core requirements; candidate shows "
            "transferable skills or minor gaps in mandatory skills, experience, or stated info."
        )
    return (
        "0-41 (Unsuitable): Significant gaps in mandatory skills, domain alignment, "
        "or confirmed qualification/experience mismatches."
    )


def _assess_experience(cand_exp, req_exp) -> Dict[str, Any]:
    if req_exp is None or req_exp == 0:
        if cand_exp is None:
            return {
                "status": "No Minimum Required (Resume Experience Unstated)",
                "candidate_years": None,
                "required_years": req_exp,
                "is_missing_info": True,
                "is_confirmed_mismatch": False,
                "detail": "Job description states no minimum years (or entry-level); resume does not explicitly list years of experience.",
            }
        return {
            "status": "Meets Requirement",
            "candidate_years": round(float(cand_exp), 1),
            "required_years": req_exp,
            "is_missing_info": False,
            "is_confirmed_mismatch": False,
            "detail": f"Candidate has ~{cand_exp:.1f} years of experience; role requires {req_exp or 0}+ years.",
        }

    if cand_exp is None:
        return {
            "status": "Missing Information (Not Stated in Resume)",
            "candidate_years": None,
            "required_years": round(float(req_exp), 1),
            "is_missing_info": True,
            "is_confirmed_mismatch": False,
            "detail": f"Job requires {req_exp:.1f}+ years, but no explicit duration or date range was detected in the resume (cannot confirm mismatch).",
        }

    if cand_exp >= req_exp:
        return {
            "status": "Meets Requirement",
            "candidate_years": round(float(cand_exp), 1),
            "required_years": round(float(req_exp), 1),
            "is_missing_info": False,
            "is_confirmed_mismatch": False,
            "detail": f"Candidate has {cand_exp:.1f} years, meeting the {req_exp:.1f}+ years requirement.",
        }

    gap = req_exp - cand_exp
    return {
        "status": "Confirmed Experience Gap",
        "candidate_years": round(float(cand_exp), 1),
        "required_years": round(float(req_exp), 1),
        "is_missing_info": False,
        "is_confirmed_mismatch": True,
        "detail": f"Candidate has {cand_exp:.1f} years vs. {req_exp:.1f}+ years required (deficit of {gap:.1f} years).",
    }


def _assess_qualification(res_parsed: Dict, jd_parsed: Dict) -> Dict[str, Any]:
    req_lvl = jd_parsed["req_deg_level"]
    cand_lvl = res_parsed["deg_level"]
    cand_snip = res_parsed["deg_snippet"]
    req_snip = jd_parsed["req_deg_snippet"]
    field_type = res_parsed["deg_field"]
    lvl_names = {0: "Not specified", 1: "Bachelor's", 2: "Master's", 3: "PhD/Doctorate"}

    if req_lvl == 0:
        return {
            "status": "Meets Requirement (No Strict Degree Floor)",
            "candidate_degree": cand_snip or "Not specified in resume",
            "required_degree": req_snip or "Any / Equivalent practical experience",
            "is_missing_info": cand_lvl == 0,
            "is_confirmed_mismatch": False,
            "detail": "JD accepts equivalent practical experience or does not mandate a specific degree tier.",
        }

    if cand_lvl == 0:
        return {
            "status": "Missing Information (Degree Not Stated in Resume)",
            "candidate_degree": None,
            "required_degree": req_snip or lvl_names[req_lvl],
            "is_missing_info": True,
            "is_confirmed_mismatch": False,
            "detail": f"JD requires {lvl_names[req_lvl]}-level qualification, but no degree was found in the resume.",
        }

    if field_type == "unrelated":
        return {
            "status": "Confirmed Field Mismatch",
            "candidate_degree": cand_snip,
            "required_degree": req_snip or lvl_names[req_lvl],
            "is_missing_info": False,
            "is_confirmed_mismatch": True,
            "detail": f"Candidate holds '{cand_snip}', which is outside the required technical/quantitative discipline.",
        }

    if cand_lvl < req_lvl:
        return {
            "status": "Confirmed Degree Level Gap",
            "candidate_degree": cand_snip,
            "required_degree": req_snip or lvl_names[req_lvl],
            "is_missing_info": False,
            "is_confirmed_mismatch": True,
            "detail": f"Candidate holds {lvl_names[cand_lvl]} ('{cand_snip}'), below the required {lvl_names[req_lvl]} level.",
        }

    return {
        "status": "Meets Requirement",
        "candidate_degree": cand_snip,
        "required_degree": req_snip or lvl_names[req_lvl],
        "is_missing_info": False,
        "is_confirmed_mismatch": False,
        "detail": f"Candidate qualification ('{cand_snip}') satisfies the {lvl_names[req_lvl]} requirement.",
    }


def predict(resume: str, job_description: str) -> Dict[str, Any]:
    """
    Evaluate candidate-job suitability from plain-text resume and job description.

    Returns a JSON-serializable dictionary containing:
    - matching_score (float, 0-100)
    - suitability ('Suitable' | 'Partially Suitable' | 'Unsuitable')
    - class_probabilities (dict)
    - matched_skills (list[str])
    - missing_mandatory_requirements (list[str])
    - experience_and_qualification_assessment (dict)
    - information_completeness (dict)
    - prediction_explanation (str)
    - score_meaning (str)
    """
    if not isinstance(resume, str) or not resume.strip():
        raise ValueError("Input 'resume' must be a non-empty string.")
    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("Input 'job_description' must be a non-empty string.")

    artifact = _load_artifact()
    pipe = artifact["pipeline"]
    model = artifact["model"]
    model_name = artifact["model_name"]

    raw_vec, scaled_vec, meta = pipe.transform_single(resume, job_description)
    X_in = scaled_vec.reshape(1, -1)

    probs = model.predict_proba(X_in)[0]
    pred_cls_idx = int(np.argmax(probs))
    suitability = CLASS_NAMES[pred_cls_idx]
    score = float(np.round(model.predict_score(X_in)[0], 1))

    jd_p = meta["jd_parsed"]
    res_p = meta["res_parsed"]

    exp_assess = _assess_experience(res_p["cand_exp"], jd_p["req_exp"])
    qual_assess = _assess_qualification(res_p, jd_p)

    missing_reqs = list(meta["missing_mandatory"])
    if exp_assess["is_confirmed_mismatch"]:
        missing_reqs.append(f"Experience: {exp_assess['detail']}")
    if qual_assess["is_confirmed_mismatch"]:
        missing_reqs.append(f"Qualification: {qual_assess['detail']}")

    warnings = []
    if exp_assess["is_missing_info"]:
        warnings.append("Experience duration not explicitly stated in resume (treated as missing information, not confirmed mismatch).")
    if qual_assess["is_missing_info"]:
        warnings.append("Academic qualification not explicitly stated in resume (treated as missing information, not confirmed mismatch).")
    if raw_vec[14] >= 5.0:  # buzzword_ratio >= 5 per 100 words
        warnings.append("High generic buzzword density detected; scoring relies on verified skills and domain alignment.")

    mand_recall_pct = int(round(raw_vec[0] * 100))
    dom_align_pct = int(round(raw_vec[12] * 100))
    explanation_parts = [
        f"Evaluated by {model_name} as '{suitability}' with a matching score of {score:.1f}/100.",
        f"Mandatory skill coverage: {mand_recall_pct}% ({len(meta['matched_mandatory'])}/{max(1, len(jd_p['mandatory_skills']))} core skills matched).",
        f"Domain alignment ({res_p['domain']} vs. {jd_p['domain']}): {dom_align_pct}%.",
        f"Experience: {exp_assess['status']}. Qualification: {qual_assess['status']}.",
    ]
    if warnings:
        explanation_parts.append("Notes: " + " ".join(warnings))

    return {
        "matching_score": score,
        "suitability": suitability,
        "class_probabilities": {
            CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(3)
        },
        "matched_skills": list(meta["matched_skills"]),
        "missing_mandatory_requirements": missing_reqs,
        "experience_and_qualification_assessment": {
            "experience": exp_assess,
            "qualification": qual_assess,
        },
        "information_completeness": {
            "experience_stated": not exp_assess["is_missing_info"],
            "qualification_stated": not qual_assess["is_missing_info"],
            "warnings": warnings,
        },
        "prediction_explanation": " ".join(explanation_parts),
        "score_meaning": _score_meaning(score),
    }
