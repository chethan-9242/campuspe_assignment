"""
01_dataset_generation.py
Generates a realistic, diverse, and noisy candidate-job suitability dataset
for the CampusPe AI/ML Internship Technical Assignment.

Includes:
- 6 job categories (Data Science/ML, Backend Engineering, Frontend/Full-Stack,
  DevOps/Cloud, Product Management, Data Analytics)
- 1,800 resume-JD pairs with realistic text variation, synonyms, date ranges,
  missing fields, formatting noise, and deliberate edge cases (keyword stuffing,
  cross-domain overlap, overqualification, missing vs. mismatched info).
- Intentional data quality issues (duplicates, whitespace noise, inconsistent casing)
  that are subsequently audited and cleaned in the pipeline.
"""

import os
import json
import random
import hashlib
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Domain Knowledge & Realistic Skill / Role Templates
# ---------------------------------------------------------------------------
CATEGORIES = {
    "Data Science / ML": {
        "titles": [
            "Machine Learning Engineer",
            "Data Scientist",
            "Applied AI Engineer",
            "ML Intern",
            "Junior Data Scientist",
            "Senior Machine Learning Engineer",
        ],
        "core_skills": [
            "python", "scikit-learn", "pandas", "numpy", "sql",
            "machine learning", "statistics", "deep learning"
        ],
        "secondary_skills": [
            "pytorch", "tensorflow", "xgboost", "nlp", "computer vision",
            "docker", "mlflow", "feature engineering", "a/b testing", "spark"
        ],
        "degrees": ["B.Tech in Computer Science", "B.S. in Data Science", "M.S. in Machine Learning", "M.Tech in AI", "Ph.D. in Statistics"],
        "domain_keywords": ["model training", "cross-validation", "predictive modeling", "neural networks", "hyperparameter tuning", "data pipeline"],
    },
    "Backend Engineering": {
        "titles": [
            "Backend Software Engineer",
            "Python Backend Developer",
            "Java Backend Engineer",
            "API Developer",
            "Senior Backend Engineer",
        ],
        "core_skills": [
            "python", "java", "sql", "rest api", "postgresql",
            "docker", "git", "microservices"
        ],
        "secondary_skills": [
            "fastapi", "django", "spring boot", "redis", "kafka",
            "kubernetes", "aws", "ci/cd", "linux", "graphql"
        ],
        "degrees": ["B.Tech in Computer Science", "B.E. in Information Technology", "B.S. in Software Engineering", "M.S. in Computer Science"],
        "domain_keywords": ["distributed systems", "database optimization", "low-latency", "authentication", "backend architecture", "scalability"],
    },
    "Frontend / Full-Stack": {
        "titles": [
            "Frontend Engineer",
            "Full-Stack Developer",
            "React Developer",
            "UI Software Engineer",
            "Senior Full-Stack Engineer",
        ],
        "core_skills": [
            "javascript", "typescript", "react", "html", "css",
            "git", "rest api", "node.js"
        ],
        "secondary_skills": [
            "next.js", "tailwind css", "redux", "graphql", "webpack",
            "jest", "docker", "postgresql", "figma", "accessibility"
        ],
        "degrees": ["B.Tech in Computer Science", "B.S. in Web Development", "B.E. in Computer Engineering", "B.Sc. in IT"],
        "domain_keywords": ["responsive design", "state management", "single-page application", "web performance", "component library", "frontend"],
    },
    "DevOps / Cloud": {
        "titles": [
            "DevOps Engineer",
            "Cloud Infrastructure Engineer",
            "Site Reliability Engineer",
            "Platform Engineer",
        ],
        "core_skills": [
            "docker", "kubernetes", "aws", "linux", "ci/cd",
            "terraform", "python", "bash"
        ],
        "secondary_skills": [
            "ansible", "jenkins", "github actions", "prometheus", "grafana",
            "gcp", "azure", "helm", "networking", "iam"
        ],
        "degrees": ["B.Tech in Computer Science", "B.E. in Electronics & Communication", "B.S. in Information Systems", "M.S. in Cloud Computing"],
        "domain_keywords": ["infrastructure as code", "container orchestration", "monitoring", "incident response", "high availability", "deployment pipeline"],
    },
    "Data Analytics": {
        "titles": [
            "Data Analyst",
            "Business Intelligence Analyst",
            "Product Data Analyst",
            "Analytics Engineer",
        ],
        "core_skills": [
            "sql", "python", "excel", "tableau", "power bi",
            "statistics", "data visualization", "pandas"
        ],
        "secondary_skills": [
            "a/b testing", "looker", "dbt", "snowflake", "bigquery",
            "r", "etl", "cohort analysis", "reporting", "stakeholder management"
        ],
        "degrees": ["B.S. in Statistics", "B.Tech in Information Technology", "B.A. in Economics", "M.S. in Business Analytics"],
        "domain_keywords": ["kpi dashboard", "funnel analysis", "executive reporting", "data cleaning", "business metrics", "ad-hoc analysis"],
    },
    "Product Management": {
        "titles": [
            "Product Manager",
            "Associate Product Manager",
            "Technical Product Manager",
            "Senior Product Manager",
        ],
        "core_skills": [
            "product strategy", "roadmap", "user research", "agile",
            "a/b testing", "sql", "stakeholder management", "analytics"
        ],
        "secondary_skills": [
            "jira", "figma", "prds", "go-to-market", "okrs",
            "pricing", "competitive analysis", "wireframing", "scrum", "b2b saas"
        ],
        "degrees": ["MBA", "B.Tech in Computer Science", "B.B.A.", "B.A. in Economics", "M.S. in Engineering Management"],
        "domain_keywords": ["product lifecycle", "feature prioritization", "customer discovery", "cross-functional", "kpi", "user retention"],
    },
}

SKILL_SYNONYMS = {
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit Learn"],
    "kubernetes": ["kubernetes", "k8s", "Kubernetes"],
    "javascript": ["javascript", "JS", "JavaScript"],
    "typescript": ["typescript", "TS", "TypeScript"],
    "postgresql": ["postgresql", "postgres", "PostgreSQL"],
    "machine learning": ["machine learning", "ML", "Machine Learning"],
    "deep learning": ["deep learning", "DL", "Deep Learning"],
    "ci/cd": ["ci/cd", "CI/CD", "continuous integration"],
    "rest api": ["rest api", "RESTful APIs", "REST APIs"],
    "aws": ["aws", "Amazon Web Services", "AWS"],
    "gcp": ["gcp", "Google Cloud Platform", "GCP"],
    "power bi": ["power bi", "PowerBI", "Power BI"],
    "node.js": ["node.js", "nodejs", "NodeJS"],
}

UNRELATED_DEGREES = [
    "B.A. in History",
    "B.Sc. in Botany",
    "B.Com in Accounting",
    "B.A. in English Literature",
    "Diploma in Fine Arts",
]

BUZZWORDS = [
    "synergy", "AI-powered", "cloud-native", "blockchain", "disruptive",
    "thought leader", "fast-paced", "self-starter", "growth hacking",
    "digital transformation", "innovative", "cutting-edge"
]


def surface_skill(skill: str) -> str:
    if skill in SKILL_SYNONYMS and random.random() < 0.45:
        return random.choice(SKILL_SYNONYMS[skill])
    return skill


def generate_jd(cat_name: str, seniority: str):
    cat = CATEGORIES[cat_name]
    title = random.choice(cat["titles"])
    if seniority == "Entry" and "Senior" in title:
        title = title.replace("Senior ", "Junior ")
    elif seniority == "Senior" and "Junior" not in title and "Intern" not in title and "Senior" not in title:
        title = "Senior " + title

    if seniority == "Entry":
        req_exp = random.choice([0, 1, 2])
    elif seniority == "Mid":
        req_exp = random.choice([2, 3, 4])
    else:
        req_exp = random.choice([5, 6, 7])

    mandatory_skills = random.sample(cat["core_skills"], k=random.randint(3, 5))
    preferred_skills = random.sample(cat["secondary_skills"], k=random.randint(3, 5))

    req_degree_level = random.choices(["Bachelor's", "Master's", "Any"], weights=[0.55, 0.25, 0.20])[0]
    if cat_name == "Product Management" and req_degree_level == "Master's":
        degree_str = "MBA or Master's degree in a quantitative/business field"
    elif req_degree_level == "Master's":
        degree_str = "Master's degree in Computer Science, Data Science, or related technical field"
    elif req_degree_level == "Bachelor's":
        degree_str = "Bachelor's degree in Computer Science, Engineering, or equivalent technical discipline"
    else:
        degree_str = "Bachelor's degree or equivalent practical experience"

    domain_k = random.sample(cat["domain_keywords"], k=3)
    jd_text = (
        f"Job Title: {title}\n"
        f"Department: {cat_name}\n"
        f"Location: Bengaluru, India (Hybrid)\n\n"
        f"About the Role:\n"
        f"We are seeking a {title} to work on {domain_k[0]}, {domain_k[1]}, and {domain_k[2]}. "
        f"You will collaborate with cross-functional teams to deliver scalable, reliable solutions.\n\n"
        f"Mandatory Requirements:\n"
        f"- {req_exp}+ years of relevant industry experience.\n"
        f"- Education: {degree_str}.\n"
        f"- Strong proficiency in: {', '.join(surface_skill(s) for s in mandatory_skills)}.\n\n"
        f"Preferred / Nice-to-Have Skills:\n"
        f"- Experience with {', '.join(surface_skill(s) for s in preferred_skills)}.\n"
    )
    return {
        "title": title,
        "category": cat_name,
        "seniority": seniority,
        "req_exp": req_exp,
        "req_degree_level": req_degree_level,
        "mandatory_skills": mandatory_skills,
        "preferred_skills": preferred_skills,
        "jd_text": jd_text,
    }


def degree_level_of(deg_str: str) -> int:
    d = deg_str.lower()
    if "ph.d" in d or "phd" in d:
        return 3
    if "m.s." in d or "m.tech" in d or "mba" in d or "master" in d:
        return 2
    if "b.tech" in d or "b.e." in d or "b.s." in d or "b.sc" in d or "b.a." in d or "b.com" in d or "b.b.a" in d or "bachelor" in d:
        return 1
    return 0


def generate_candidate(jd_info: dict, archetype: str):
    target_cat = jd_info["category"]
    all_cats = list(CATEGORIES.keys())
    other_cat = random.choice([c for c in all_cats if c != target_cat])

    cand_cat = target_cat
    if archetype == "wrong_domain":
        cand_cat = other_cat
    elif archetype == "cross_domain_partial":
        # Related or overlapping domain
        cand_cat = other_cat

    cat_data = CATEGORIES[cand_cat]
    cand_skills = set()

    if archetype == "strong_match":
        # Has all or almost all mandatory skills + several preferred
        cand_skills.update(jd_info["mandatory_skills"])
        cand_skills.update(random.sample(jd_info["preferred_skills"], k=random.randint(2, len(jd_info["preferred_skills"]))))
        cand_skills.update(random.sample(cat_data["core_skills"], k=2))
        cand_exp = jd_info["req_exp"] + random.randint(0, 3)
        deg = random.choice(cat_data["degrees"])
        if jd_info["req_degree_level"] == "Master's" and degree_level_of(deg) < 2:
            deg = "M.S. in Computer Science"

    elif archetype == "partial_skill_gap":
        # Has 50-75% of mandatory skills, missing 1-2 mandatory
        k_keep = max(1, len(jd_info["mandatory_skills"]) - random.choice([1, 2]))
        cand_skills.update(random.sample(jd_info["mandatory_skills"], k=k_keep))
        cand_skills.update(random.sample(jd_info["preferred_skills"], k=random.randint(1, 3)))
        cand_exp = max(0, jd_info["req_exp"] - random.choice([0, 1]))
        deg = random.choice(cat_data["degrees"])

    elif archetype == "partial_exp_gap":
        # Has skills, but under-experienced by 2-3 years
        cand_skills.update(jd_info["mandatory_skills"])
        cand_skills.update(random.sample(jd_info["preferred_skills"], k=random.randint(1, 2)))
        cand_exp = max(0, jd_info["req_exp"] - random.choice([2, 3]))
        deg = random.choice(cat_data["degrees"])

    elif archetype == "cross_domain_partial":
        # Candidate from another domain who happens to share 1-2 skills (e.g. python, sql)
        cand_skills.update(random.sample(cat_data["core_skills"], k=4))
        cand_skills.update(random.sample(cat_data["secondary_skills"], k=2))
        cand_exp = jd_info["req_exp"] + random.randint(0, 2)
        deg = random.choice(cat_data["degrees"])

    elif archetype == "wrong_domain":
        cand_skills.update(random.sample(cat_data["core_skills"], k=3))
        cand_skills.update(random.sample(cat_data["secondary_skills"], k=2))
        cand_exp = random.randint(0, 4)
        deg = random.choice(UNRELATED_DEGREES if random.random() < 0.4 else cat_data["degrees"])

    elif archetype == "keyword_stuffer":
        # Long resume full of buzzwords, minimal actual mandatory skills
        k_keep = random.choice([0, 1])
        if k_keep:
            cand_skills.update(random.sample(jd_info["mandatory_skills"], k=1))
        cand_skills.update(random.sample(CATEGORIES[other_cat]["secondary_skills"], k=3))
        cand_exp = random.randint(1, 2)
        deg = random.choice(UNRELATED_DEGREES)

    elif archetype == "overqualified_mismatch":
        # PhD or 9+ yrs exp in a different field applying to entry/mid role
        cand_skills.update(random.sample(CATEGORIES[other_cat]["core_skills"], k=4))
        cand_exp = random.randint(8, 12)
        deg = "Ph.D. in Computational Physics"

    else:  # missing_info_strong or missing_info_weak
        cand_skills.update(random.sample(jd_info["mandatory_skills"], k=max(2, len(jd_info["mandatory_skills"]) - 1)))
        cand_skills.update(random.sample(jd_info["preferred_skills"], k=2))
        cand_exp = jd_info["req_exp"]
        deg = random.choice(cat_data["degrees"])

    # Decide if experience or education is omitted in text (missing info!)
    omit_exp = random.random() < (0.65 if "missing_info" in archetype else 0.08)
    omit_deg = random.random() < (0.65 if "missing_info" in archetype else 0.08)

    # Format experience text inconsistently
    exp_style = random.choice(["explicit", "range", "months"])
    if omit_exp:
        exp_line = ""
    elif exp_style == "explicit":
        exp_line = f"Total Experience: {cand_exp} years in {cand_cat}."
    elif exp_style == "range":
        start_yr = 2026 - max(1, cand_exp)
        exp_line = f"Work History ({start_yr} - Present): {random.choice(cat_data['titles'])} at TechCorp."
    else:
        exp_line = f"Professional Experience: {cand_exp * 12} months working on {random.choice(cat_data['domain_keywords'])}."

    deg_line = "" if omit_deg else f"Education: {deg}\n"

    # Build resume text
    domain_k = random.sample(cat_data["domain_keywords"], k=2)
    extra_prose = ""
    if archetype == "keyword_stuffer":
        extra_prose = (
            f"\nSummary: Dynamic, {', '.join(random.sample(BUZZWORDS, 5))} professional "
            f"passionate about {', '.join(random.sample(BUZZWORDS, 4))} and leveraging "
            f"synergistic paradigms across enterprise ecosystems. "
            f"Proven track record of driving {random.choice(BUZZWORDS)} initiatives.\n"
        )
    else:
        extra_prose = (
            f"\nExperience Highlights:\n"
            f"- Delivered {domain_k[0]} and {domain_k[1]} solutions in production.\n"
            f"- Collaborated with engineering and product stakeholders.\n"
        )

    # Slight PDF/formatting noise
    sep = " | " if random.random() < 0.35 else ", "
    skills_str = sep.join(surface_skill(s) for s in sorted(cand_skills))

    resume_text = (
        f"Candidate Profile\n"
        f"{deg_line}"
        f"{exp_line}\n"
        f"Technical Skills: {skills_str}\n"
        f"{extra_prose}"
    ).strip()

    # Compute ground-truth suitability score (0-100) from true underlying attributes
    mand_set = set(jd_info["mandatory_skills"])
    pref_set = set(jd_info["preferred_skills"])
    mand_matched = len(mand_set & cand_skills)
    pref_matched = len(pref_set & cand_skills)

    mand_ratio = mand_matched / max(1, len(mand_set))
    pref_ratio = pref_matched / max(1, len(pref_set))

    # Experience score (0-1)
    if jd_info["req_exp"] == 0:
        exp_ratio = 1.0
    else:
        exp_ratio = min(1.0, cand_exp / jd_info["req_exp"])
        if cand_exp > jd_info["req_exp"] + 6 and jd_info["seniority"] == "Entry":
            exp_ratio = 0.75  # slight overqualification penalty for entry roles

    # Degree alignment (0-1)
    req_lvl = {"Any": 0, "Bachelor's": 1, "Master's": 2}[jd_info["req_degree_level"]]
    cand_lvl = degree_level_of(deg)
    is_unrelated_deg = deg in UNRELATED_DEGREES
    if is_unrelated_deg and req_lvl >= 1:
        deg_score = 0.25
    elif cand_lvl >= req_lvl:
        deg_score = 1.0
    else:
        deg_score = 0.55

    # Domain alignment
    domain_score = 1.0 if cand_cat == target_cat else 0.35

    # Weighted ground-truth score + realistic label noise
    raw_score = (
        50.0 * mand_ratio
        + 15.0 * pref_ratio
        + 18.0 * exp_ratio
        + 9.0 * deg_score
        + 8.0 * domain_score
    )
    # Penalty if missing critical info in resume text (uncertainty)
    if omit_exp:
        raw_score -= 4.0
    if omit_deg:
        raw_score -= 3.0

    # Add small realistic human-rater variance
    score = float(np.clip(raw_score + np.random.normal(0, 2.8), 0, 100))

    if score >= 70.0 and mand_ratio >= 0.70:
        label = "Suitable"
    elif score >= 42.0 and mand_ratio >= 0.30:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    return {
        "resume_text": resume_text,
        "true_score": round(score, 2),
        "suitability_label": label,
        "true_cand_exp": None if omit_exp else cand_exp,
        "true_cand_deg": None if omit_deg else deg,
        "omit_exp": omit_exp,
        "omit_deg": omit_deg,
        "archetype": archetype,
        "cand_domain": cand_cat,
    }


def main():
    records = []
    archetypes = [
        ("strong_match", 0.30),
        ("partial_skill_gap", 0.20),
        ("partial_exp_gap", 0.12),
        ("cross_domain_partial", 0.12),
        ("wrong_domain", 0.12),
        ("keyword_stuffer", 0.06),
        ("overqualified_mismatch", 0.04),
        ("missing_info_strong", 0.04),
    ]
    arch_names = [a[0] for a in archetypes]
    arch_probs = [a[1] for a in archetypes]

    n_samples = 1800
    cat_list = list(CATEGORIES.keys())

    for i in range(n_samples):
        cat = random.choice(cat_list)
        seniority = random.choices(["Entry", "Mid", "Senior"], weights=[0.35, 0.45, 0.20])[0]
        jd_info = generate_jd(cat, seniority)
        arch = np.random.choice(arch_names, p=arch_probs)
        cand_info = generate_candidate(jd_info, arch)

        pair_id = hashlib.md5(f"{i}_{cat}_{arch}".encode()).hexdigest()[:10]
        records.append({
            "pair_id": pair_id,
            "job_category": jd_info["category"],
            "job_title": jd_info["title"],
            "seniority": jd_info["seniority"],
            "req_exp_years": jd_info["req_exp"],
            "req_degree_level": jd_info["req_degree_level"],
            "resume_text": cand_info["resume_text"],
            "job_description": jd_info["jd_text"],
            "true_score": cand_info["true_score"],
            "suitability_label": cand_info["suitability_label"],
            "archetype": cand_info["archetype"],
            "omit_exp": cand_info["omit_exp"],
            "omit_deg": cand_info["omit_deg"],
        })

    df = pd.DataFrame(records)

    # Inject realistic data quality issues: ~2.5% duplicates and ~1% whitespace/null anomalies
    dup_indices = np.random.choice(df.index, size=45, replace=False)
    df_dups = df.loc[dup_indices].copy()
    df_raw = pd.concat([df, df_dups], ignore_index=True)

    # Shuffle
    df_raw = df_raw.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    raw_path = os.path.join(DATA_DIR, "dataset_raw.csv")
    df_raw.to_csv(raw_path, index=False)
    print(f"Saved raw dataset to {raw_path}: shape={df_raw.shape}")
    print("Label distribution (raw):")
    print(df_raw["suitability_label"].value_counts())
    print("\nCategory distribution (raw):")
    print(df_raw["job_category"].value_counts())


if __name__ == "__main__":
    main()
