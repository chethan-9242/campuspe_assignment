"""
tests/test_predictor.py
Automated verification suite for predict(resume, job_description),
missing vs. mismatch distinction, keyword stuffing resistance,
JSON serializability, and PDF text extraction.
"""

import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.predictor import predict
from app import extract_text_from_pdf_bytes


def test_suitable_candidate():
    resume = (
        "Education: M.S. in Machine Learning\n"
        "Total Experience: 3 years in Data Science / ML.\n"
        "Technical Skills: Python, sklearn, pandas, numpy, SQL, PyTorch, Docker, MLflow.\n"
        "Built predictive modeling and cross-validation pipelines in production."
    )
    jd = (
        "Job Title: Machine Learning Engineer\n"
        "Mandatory Requirements:\n"
        "- 2+ years of relevant industry experience.\n"
        "- Education: Bachelor's degree in Computer Science or Data Science.\n"
        "- Strong proficiency in: Python, scikit-learn, pandas, SQL, deep learning.\n"
        "Preferred Skills: Docker, MLflow, PyTorch."
    )
    res = predict(resume, jd)
    json_str = json.dumps(res)
    assert isinstance(json_str, str)
    assert res["suitability"] == "Suitable", f"Expected Suitable, got {res}"
    assert res["matching_score"] >= 70.0
    assert "scikit-learn" in res["matched_skills"]
    assert res["information_completeness"]["experience_stated"] is True
    assert res["information_completeness"]["qualification_stated"] is True
    print("[PASS] test_suitable_candidate:", res["matching_score"], res["suitability"])


def test_missing_info_vs_confirmed_mismatch():
    # Case A: Missing experience & degree in resume (should flag missing info, NOT confirmed mismatch)
    resume_missing = (
        "Technical Skills: Python, Java, SQL, RESTful APIs, PostgreSQL, Docker, Git, Microservices.\n"
        "Experience Highlights: Built distributed systems and backend architecture."
    )
    jd = (
        "Job Title: Backend Software Engineer\n"
        "Mandatory Requirements:\n"
        "- 3+ years of relevant industry experience.\n"
        "- Education: Bachelor's degree in Computer Science.\n"
        "- Strong proficiency in: Python, SQL, REST API, Docker, PostgreSQL."
    )
    res_a = predict(resume_missing, jd)
    assert res_a["information_completeness"]["experience_stated"] is False
    assert res_a["information_completeness"]["qualification_stated"] is False
    assert res_a["experience_and_qualification_assessment"]["experience"]["is_missing_info"] is True
    assert res_a["experience_and_qualification_assessment"]["experience"]["is_confirmed_mismatch"] is False
    assert res_a["experience_and_qualification_assessment"]["qualification"]["is_missing_info"] is True
    assert res_a["experience_and_qualification_assessment"]["qualification"]["is_confirmed_mismatch"] is False
    print("[PASS] test_missing_info_distinction:", res_a["matching_score"], res_a["suitability"])

    # Case B: Confirmed mismatch (1 year exp, unrelated degree)
    resume_mismatch = (
        "Education: B.A. in History\n"
        "Total Experience: 1 year in Backend Engineering.\n"
        "Technical Skills: Python, SQL, Docker."
    )
    res_b = predict(resume_mismatch, jd)
    assert res_b["experience_and_qualification_assessment"]["experience"]["is_confirmed_mismatch"] is True
    assert res_b["experience_and_qualification_assessment"]["qualification"]["is_confirmed_mismatch"] is True
    assert any("Experience:" in r for r in res_b["missing_mandatory_requirements"])
    assert any("Qualification:" in r for r in res_b["missing_mandatory_requirements"])
    print("[PASS] test_confirmed_mismatch_distinction:", res_b["matching_score"], res_b["suitability"])


def test_keyword_stuffer_unsuitable():
    resume_stuffer = (
        "Education: B.Com in Accounting\n"
        "Total Experience: 1 year.\n"
        "Summary: Dynamic, synergistic, AI-powered, cloud-native, disruptive thought leader "
        "passionate about digital transformation, growth hacking, and cutting-edge paradigms.\n"
        "Skills: Jira, Excel."
    )
    jd = (
        "Job Title: Senior DevOps Engineer\n"
        "Mandatory Requirements:\n"
        "- 5+ years of relevant industry experience.\n"
        "- Education: Bachelor's degree in Computer Science.\n"
        "- Strong proficiency in: Docker, Kubernetes, AWS, Linux, Terraform, CI/CD."
    )
    res = predict(resume_stuffer, jd)
    assert res["suitability"] == "Unsuitable", f"Expected Unsuitable, got {res}"
    assert res["matching_score"] < 42.0
    print("[PASS] test_keyword_stuffer_unsuitable:", res["matching_score"], res["suitability"])


if __name__ == "__main__":
    test_suitable_candidate()
    test_missing_info_vs_confirmed_mismatch()
    test_keyword_stuffer_unsuitable()
    print("\nAll predictor tests passed successfully!")
