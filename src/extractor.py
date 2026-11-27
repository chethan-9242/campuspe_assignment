"""
src/extractor.py
Structured NLP & domain-aware parser for unstructured resumes and job descriptions.
Handles synonym normalization, missing vs. confirmed mismatches, date-range experience
extraction, and PDF text cleanup.
"""

import re
from typing import Dict, List, Optional, Tuple, Set

# Canonical skill taxonomy + regex patterns for synonyms
SKILL_PATTERNS: Dict[str, List[str]] = {
    "python": [r"\bpython\b"],
    "java": [r"\bjava\b"],
    "javascript": [r"\bjavascript\b", r"\bjs\b"],
    "typescript": [r"\btypescript\b", r"\bts\b"],
    "sql": [r"\bsql\b", r"\bmysql\b", r"\btsql\b", r"\bpl/sql\b"],
    "postgresql": [r"\bpostgresql\b", r"\bpostgres\b"],
    "scikit-learn": [r"\bscikit-learn\b", r"\bsklearn\b", r"\bscikit learn\b"],
    "pandas": [r"\bpandas\b"],
    "numpy": [r"\bnumpy\b"],
    "machine learning": [r"\bmachine learning\b", r"\bml\b"],
    "deep learning": [r"\bdeep learning\b", r"\bdl\b"],
    "statistics": [r"\bstatistics\b", r"\bstatistical\b"],
    "pytorch": [r"\bpytorch\b"],
    "tensorflow": [r"\btensorflow\b"],
    "xgboost": [r"\bxgboost\b"],
    "nlp": [r"\bnlp\b", r"\bnatural language processing\b"],
    "computer vision": [r"\bcomputer vision\b", r"\bopencv\b"],
    "mlflow": [r"\bmlflow\b"],
    "feature engineering": [r"\bfeature engineering\b"],
    "a/b testing": [r"\ba/b testing\b", r"\bab testing\b"],
    "spark": [r"\bspark\b", r"\bpyspark\b"],
    "rest api": [r"\brest api\b", r"\brestful apis?\b", r"\brest apis?\b"],
    "docker": [r"\bdocker\b"],
    "git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "microservices": [r"\bmicroservices?\b"],
    "fastapi": [r"\bfastapi\b"],
    "django": [r"\bdjango\b"],
    "spring boot": [r"\bspring boot\b"],
    "redis": [r"\bredis\b"],
    "kafka": [r"\bkafka\b"],
    "kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "aws": [r"\baws\b", r"\bamazon web services\b"],
    "gcp": [r"\bgcp\b", r"\bgoogle cloud platform\b", r"\bgoogle cloud\b"],
    "azure": [r"\bazure\b"],
    "ci/cd": [r"\bci/cd\b", r"\bcontinuous integration\b"],
    "linux": [r"\blinux\b", r"\bubuntu\b"],
    "graphql": [r"\bgraphql\b"],
    "react": [r"\breact\b", r"\breact\.js\b", r"\breactjs\b"],
    "html": [r"\bhtml5?\b"],
    "css": [r"\bcss3?\b"],
    "node.js": [r"\bnode\.js\b", r"\bnodejs\b"],
    "next.js": [r"\bnext\.js\b", r"\bnextjs\b"],
    "tailwind css": [r"\btailwind\b", r"\btailwind css\b"],
    "redux": [r"\bredux\b"],
    "webpack": [r"\bwebpack\b"],
    "jest": [r"\bjest\b"],
    "figma": [r"\bfigma\b"],
    "accessibility": [r"\baccessibility\b", r"\bwcag\b"],
    "terraform": [r"\bterraform\b"],
    "bash": [r"\bbash\b", r"\bshell scripting\b"],
    "ansible": [r"\bansible\b"],
    "jenkins": [r"\bjenkins\b"],
    "github actions": [r"\bgithub actions\b"],
    "prometheus": [r"\bprometheus\b"],
    "grafana": [r"\bgrafana\b"],
    "helm": [r"\bhelm\b"],
    "networking": [r"\bnetworking\b", r"\btcp/ip\b"],
    "iam": [r"\biam\b"],
    "excel": [r"\bexcel\b", r"\bmicrosoft excel\b"],
    "tableau": [r"\btableau\b"],
    "power bi": [r"\bpower bi\b", r"\bpowerbi\b"],
    "data visualization": [r"\bdata visualization\b", r"\bmatplotlib\b", r"\bseaborn\b"],
    "looker": [r"\blooker\b"],
    "dbt": [r"\bdbt\b"],
    "snowflake": [r"\bsnowflake\b"],
    "bigquery": [r"\bbigquery\b"],
    "r": [r"\br programming\b", r"(?:skills|with|in|using)[^.\n]*\br\b"],
    "etl": [r"\betl\b"],
    "cohort analysis": [r"\bcohort analysis\b"],
    "reporting": [r"\breporting\b"],
    "stakeholder management": [r"\bstakeholder management\b"],
    "product strategy": [r"\bproduct strategy\b"],
    "roadmap": [r"\broadmap\b", r"\broadmapping\b"],
    "user research": [r"\buser research\b", r"\bcustomer discovery\b"],
    "agile": [r"\bagile\b"],
    "analytics": [r"\banalytics\b", r"\bproduct analytics\b"],
    "jira": [r"\bjira\b"],
    "prds": [r"\bprds?\b"],
    "go-to-market": [r"\bgo-to-market\b", r"\bgtm\b"],
    "okrs": [r"\bokrs?\b"],
    "pricing": [r"\bpricing\b"],
    "competitive analysis": [r"\bcompetitive analysis\b"],
    "wireframing": [r"\bwireframing\b", r"\bwireframes\b"],
    "scrum": [r"\bscrum\b"],
    "b2b saas": [r"\bb2b saas\b"],
}

COMPILED_SKILL_PATTERNS: Dict[str, List[re.Pattern]] = {
    skill: [re.compile(pat, re.IGNORECASE) for pat in pats]
    for skill, pats in SKILL_PATTERNS.items()
}

DOMAIN_PROFILES: Dict[str, Set[str]] = {
    "Data Science / ML": {"python", "scikit-learn", "pandas", "numpy", "machine learning", "deep learning", "pytorch", "tensorflow", "xgboost", "statistics", "nlp", "computer vision", "mlflow", "feature engineering"},
    "Backend Engineering": {"python", "java", "sql", "rest api", "postgresql", "docker", "microservices", "fastapi", "django", "spring boot", "redis", "kafka", "graphql"},
    "Frontend / Full-Stack": {"javascript", "typescript", "react", "html", "css", "node.js", "next.js", "tailwind css", "redux", "webpack", "jest", "figma", "accessibility"},
    "DevOps / Cloud": {"docker", "kubernetes", "aws", "linux", "ci/cd", "terraform", "bash", "ansible", "jenkins", "github actions", "prometheus", "grafana", "helm", "gcp", "azure"},
    "Data Analytics": {"sql", "excel", "tableau", "power bi", "statistics", "data visualization", "pandas", "looker", "dbt", "snowflake", "bigquery", "etl", "cohort analysis"},
    "Product Management": {"product strategy", "roadmap", "user research", "agile", "a/b testing", "stakeholder management", "analytics", "jira", "prds", "go-to-market", "okrs", "scrum"},
}

BUZZWORDS = {
    "synergy", "synergistic", "ai-powered", "cloud-native", "blockchain", "disruptive",
    "thought leader", "fast-paced", "self-starter", "growth hacking",
    "digital transformation", "innovative", "cutting-edge", "paradigm"
}

TECHNICAL_DEGREE_FIELDS = [
    "computer science", "data science", "machine learning", "artificial intelligence",
    "software engineering", "information technology", "computer engineering",
    "statistics", "mathematics", "electronics", "cloud computing", "analytics",
    "engineering", "b.tech", "b.e.", "m.tech", "bca", "mca", "ai"
]

BUSINESS_DEGREE_FIELDS = [
    "mba", "business", "economics", "management", "b.b.a", "commerce", "finance"
]

UNRELATED_DEGREE_FIELDS = [
    "history", "botany", "english literature", "fine arts", "music", "sociology"
]


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Repair PDF line-break hyphenations
    text = re.sub(r"-\s*\n\s*", "", text)
    # Replace bullets and pipes with commas/spaces
    text = re.sub(r"[•●▪▸|]+", ", ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_skills(text: str) -> List[str]:
    if not text:
        return []
    found = []
    for skill, patterns in COMPILED_SKILL_PATTERNS.items():
        for pat in patterns:
            if pat.search(text):
                found.append(skill)
                break
    return sorted(found)


def extract_experience_years(text: str) -> Optional[float]:
    if not text:
        return None
    # Explicit years: "5+ years", "3 years", "2.5 yrs"
    m_years = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", text, flags=re.IGNORECASE)
    if m_years:
        vals = [float(x) for x in m_years if float(x) <= 40.0]
        if vals:
            return max(vals)

    # Explicit months: "24 months"
    m_months = re.findall(r"(\d+)\s*(?:months?|mos?)\b", text, flags=re.IGNORECASE)
    if m_months:
        vals = [float(x) / 12.0 for x in m_months if float(x) <= 240]
        if vals:
            return round(max(vals), 2)

    # Date ranges: "2021 - Present", "2019 - 2023"
    ranges = re.findall(r"(20\d{2}|19\d{2})\s*[-–to]+\s*(present|current|20\d{2})", text, flags=re.IGNORECASE)
    if ranges:
        total = 0.0
        for start_s, end_s in ranges:
            start_y = int(start_s)
            end_y = 2026 if end_s.lower() in ("present", "current") else int(end_s)
            if 1980 <= start_y <= end_y <= 2027:
                total += (end_y - start_y)
        if total > 0:
            return float(min(total, 40.0))

    return None


def extract_degree_info(text: str) -> Tuple[int, Optional[str], str]:
    """
    Returns (degree_level, degree_snippet, field_type)
    degree_level: 0=missing, 1=Bachelor's, 2=Master's, 3=PhD
    field_type: 'technical', 'business', 'unrelated', 'unknown'
    """
    if not text:
        return 0, None, "unknown"

    low = text.lower()
    level = 0
    snippet = None

    phd_pat = re.search(r"\b(ph\.?d\.?|doctorate)\b[^\n,;.]*", low)
    ms_pat = re.search(r"\b(m\.?s\.?|m\.?tech|master'?s?|mba|m\.?c\.?a\.?)\b[^\n,;.]*", low)
    bs_pat = re.search(r"\b(b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc|b\.?a\.?|b\.?com|b\.?b\.?a|bachelor'?s?|b\.?c\.?a\.?|diploma)\b[^\n,;.]*", low)

    if phd_pat:
        level = 3
        snippet = phd_pat.group(0).strip()
    elif ms_pat:
        level = 2
        snippet = ms_pat.group(0).strip()
    elif bs_pat:
        level = 1
        snippet = bs_pat.group(0).strip()

    if level == 0:
        return 0, None, "unknown"

    # Determine field type
    context = snippet + " " + low
    if any(f in context for f in UNRELATED_DEGREE_FIELDS):
        field_type = "unrelated"
    elif any(f in context for f in TECHNICAL_DEGREE_FIELDS):
        field_type = "technical"
    elif any(f in context for f in BUSINESS_DEGREE_FIELDS):
        field_type = "business"
    else:
        field_type = "general"

    return level, snippet, field_type


def parse_job_description(jd_text: str) -> Dict:
    """Extracts mandatory/preferred skills, experience, degree, and domain from JD."""
    cleaned = clean_text(jd_text)
    low = jd_text.lower() if isinstance(jd_text, str) else ""

    # Split into mandatory vs preferred sections if headers exist
    mand_section = jd_text
    pref_section = ""

    pref_split = re.split(r"(?:preferred|nice[- ]to[- ]have|bonus|optional|plus)\s*(?:skills|requirements|qualifications)?\s*:", jd_text, flags=re.IGNORECASE)
    if len(pref_split) > 1:
        mand_section = pref_split[0]
        pref_section = " ".join(pref_split[1:])

    mand_skills = extract_skills(mand_section)
    pref_skills = [s for s in extract_skills(pref_section) if s not in mand_skills]

    # Fallback: if JD has no clear section split or no skills in mand_section
    all_skills = extract_skills(cleaned)
    if not mand_skills and all_skills:
        mand_skills = all_skills

    req_exp = extract_experience_years(mand_section)
    if req_exp is None:
        req_exp = extract_experience_years(cleaned)

    req_deg_level, req_deg_snippet, _ = extract_degree_info(mand_section)
    if "or equivalent practical experience" in low or "any degree" in low:
        req_deg_level = 0

    # Infer JD domain
    jd_skill_set = set(all_skills)
    best_domain = "General"
    best_overlap = 0
    for dom, prof in DOMAIN_PROFILES.items():
        ov = len(jd_skill_set & prof)
        if ov > best_overlap:
            best_overlap = ov
            best_domain = dom

    return {
        "cleaned_text": cleaned,
        "mandatory_skills": mand_skills,
        "preferred_skills": pref_skills,
        "all_skills": all_skills,
        "req_exp": req_exp,
        "req_deg_level": req_deg_level,
        "req_deg_snippet": req_deg_snippet,
        "domain": best_domain,
    }


def parse_resume(resume_text: str) -> Dict:
    """Extracts skills, experience, degree, buzzwords, and domain from resume."""
    cleaned = clean_text(resume_text)
    skills = extract_skills(cleaned)
    cand_exp = extract_experience_years(resume_text)
    deg_level, deg_snippet, deg_field = extract_degree_info(resume_text)

    words = re.findall(r"\b\w+\b", cleaned.lower())
    word_count = max(1, len(words))
    low = cleaned.lower()
    buzz_count = sum(1 for bw in BUZZWORDS if bw in low)

    skill_set = set(skills)
    best_domain = "General"
    best_overlap = 0
    for dom, prof in DOMAIN_PROFILES.items():
        ov = len(skill_set & prof)
        if ov > best_overlap:
            best_overlap = ov
            best_domain = dom

    return {
        "cleaned_text": cleaned,
        "skills": skills,
        "cand_exp": cand_exp,
        "deg_level": deg_level,
        "deg_snippet": deg_snippet,
        "deg_field": deg_field,
        "word_count": word_count,
        "buzz_count": buzz_count,
        "domain": best_domain,
    }
