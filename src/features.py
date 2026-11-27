"""
src/features.py
Leakage-free feature engineering pipeline for Candidate-Job Suitability.
- TF-IDF Vectorizer (unigrams + bigrams) implemented in pure NumPy/SciPy,
  strictly fit on the training split only.
- 18 structured & interaction features extracted via src/extractor.py.
- StandardScaler fit strictly on the training split only.
"""

import re
import math
from collections import Counter
from typing import List, Dict, Tuple
import numpy as np

from src.extractor import parse_job_description, parse_resume, DOMAIN_PROFILES

FEATURE_NAMES = [
    "mandatory_skill_recall",
    "preferred_skill_recall",
    "overall_skill_jaccard",
    "missing_mandatory_count",
    "exp_ratio_capped",
    "exp_deficit",
    "exp_missing",
    "overqualified_flag",
    "degree_match_score",
    "degree_missing",
    "degree_confirmed_mismatch",
    "tfidf_cosine_sim",
    "domain_alignment_score",
    "resume_word_count",
    "buzzword_ratio",
    "skill_density",
    "mand_x_exp_interaction",
    "mand_x_domain_interaction",
]


class SimpleTfidfVectorizer:
    """Pure-NumPy TF-IDF vectorizer with sublinear TF and L2 normalization."""

    def __init__(self, max_features: int = 800, min_df: int = 3):
        self.max_features = max_features
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9\+\#\.]{2,}", text.lower())
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def fit(self, texts: List[str]) -> "SimpleTfidfVectorizer":
        df_counts: Counter = Counter()
        n_docs = len(texts)
        for txt in texts:
            unique_toks = set(self._tokenize(txt))
            for t in unique_toks:
                df_counts[t] += 1

        # Filter by min_df and keep top max_features by document frequency
        valid = [(tok, cnt) for tok, cnt in df_counts.items() if cnt >= self.min_df]
        valid.sort(key=lambda x: (-x[1], x[0]))
        valid = valid[: self.max_features]

        self.vocab = {tok: idx for idx, (tok, _) in enumerate(valid)}
        self.idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for _, cnt in valid],
            dtype=np.float64,
        )
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        n_docs = len(texts)
        n_feats = len(self.vocab)
        mat = np.zeros((n_docs, n_feats), dtype=np.float64)
        for i, txt in enumerate(texts):
            counts = Counter(self._tokenize(txt))
            for tok, cnt in counts.items():
                idx = self.vocab.get(tok)
                if idx is not None:
                    tf = 1.0 + math.log(cnt)
                    mat[i, idx] = tf * self.idf[idx]
            norm = np.linalg.norm(mat[i])
            if norm > 0:
                mat[i] /= norm
        return mat


class FeaturePipeline:
    """End-to-end leakage-free feature extractor and scaler."""

    def __init__(self, max_tfidf_features: int = 800):
        self.tfidf = SimpleTfidfVectorizer(max_features=max_tfidf_features, min_df=3)
        self.mean_: np.ndarray = np.array([])
        self.scale_: np.ndarray = np.array([])
        self.is_fitted: bool = False

    def _compute_pair_features(
        self, resume_text: str, jd_text: str, tfidf_sim: float
    ) -> Tuple[np.ndarray, Dict]:
        jd = parse_job_description(jd_text)
        res = parse_resume(resume_text)

        mand_set = set(jd["mandatory_skills"])
        pref_set = set(jd["preferred_skills"])
        all_jd_set = set(jd["all_skills"])
        cand_set = set(res["skills"])

        matched_mand = sorted(mand_set & cand_set)
        missing_mand = sorted(mand_set - cand_set)

        mand_recall = len(matched_mand) / max(1, len(mand_set))
        pref_recall = len(pref_set & cand_set) / max(1, len(pref_set)) if pref_set else mand_recall
        union_len = len(all_jd_set | cand_set)
        jaccard = len(all_jd_set & cand_set) / max(1, union_len)
        missing_mand_cnt = float(len(missing_mand))

        # Experience handling: separate missingness from confirmed deficit
        req_exp = jd["req_exp"]
        cand_exp = res["cand_exp"]
        exp_missing = 1.0 if cand_exp is None else 0.0

        if req_exp is None or req_exp == 0:
            exp_ratio = 1.0 if cand_exp is not None else 0.85
            exp_deficit = 0.0
            overqualified = 1.0 if (cand_exp is not None and cand_exp >= 7.0) else 0.0
        else:
            if cand_exp is None:
                exp_ratio = 0.65  # neutral uncertainty prior
                exp_deficit = 0.0
                overqualified = 0.0
            else:
                exp_ratio = min(1.5, cand_exp / req_exp)
                exp_deficit = max(0.0, req_exp - cand_exp)
                overqualified = 1.0 if (cand_exp - req_exp >= 5.0 and req_exp <= 2.0) else 0.0

        # Degree handling: separate missingness from confirmed mismatch
        req_deg = jd["req_deg_level"]
        cand_deg = res["deg_level"]
        deg_missing = 1.0 if cand_deg == 0 else 0.0
        deg_field = res["deg_field"]

        if req_deg == 0:
            deg_match = 1.0 if cand_deg > 0 else 0.8
            deg_mismatch = 0.0
        else:
            if cand_deg == 0:
                deg_match = 0.65
                deg_mismatch = 0.0
            elif deg_field == "unrelated":
                deg_match = 0.20
                deg_mismatch = 1.0
            elif cand_deg < req_deg:
                deg_match = 0.50
                deg_mismatch = 1.0
            else:
                deg_match = 1.0
                deg_mismatch = 0.0

        # Domain alignment
        domain_align = 1.0 if (jd["domain"] == res["domain"] and jd["domain"] != "General") else 0.25
        if jd["domain"] in DOMAIN_PROFILES and cand_set:
            dom_overlap = len(cand_set & DOMAIN_PROFILES[jd["domain"]]) / max(1, len(DOMAIN_PROFILES[jd["domain"]]))
            domain_align = 0.5 * domain_align + 0.5 * min(1.0, dom_overlap * 2.0)

        word_cnt = float(res["word_count"])
        buzz_ratio = (res["buzz_count"] / max(1.0, word_cnt)) * 100.0
        skill_density = (len(cand_set) / max(1.0, word_cnt)) * 100.0

        mand_x_exp = mand_recall * min(1.0, exp_ratio)
        mand_x_dom = mand_recall * domain_align

        vec = np.array([
            mand_recall,
            pref_recall,
            jaccard,
            missing_mand_cnt,
            exp_ratio,
            exp_deficit,
            exp_missing,
            overqualified,
            deg_match,
            deg_missing,
            deg_mismatch,
            tfidf_sim,
            domain_align,
            word_cnt,
            buzz_ratio,
            skill_density,
            mand_x_exp,
            mand_x_dom,
        ], dtype=np.float64)

        meta = {
            "jd_parsed": jd,
            "res_parsed": res,
            "matched_skills": matched_mand + sorted((pref_set & cand_set) - set(matched_mand)),
            "matched_mandatory": matched_mand,
            "missing_mandatory": missing_mand,
            "extra_skills": sorted(cand_set - all_jd_set),
        }
        return vec, meta

    def fit(self, resumes: List[str], jds: List[str]) -> "FeaturePipeline":
        corpus = list(resumes) + list(jds)
        self.tfidf.fit(corpus)
        X_raw = self._extract_raw_matrix(resumes, jds)
        self.mean_ = X_raw.mean(axis=0)
        self.scale_ = X_raw.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        self.is_fitted = True
        return self

    def _extract_raw_matrix(self, resumes: List[str], jds: List[str]) -> np.ndarray:
        res_vecs = self.tfidf.transform(resumes)
        jd_vecs = self.tfidf.transform(jds)
        # Cosine similarity (already L2 normalized)
        sims = np.sum(res_vecs * jd_vecs, axis=1)
        rows = []
        for r, j, s in zip(resumes, jds, sims):
            vec, _ = self._compute_pair_features(r, j, float(s))
            rows.append(vec)
        return np.vstack(rows)

    def transform(self, resumes: List[str], jds: List[str]) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform().")
        X_raw = self._extract_raw_matrix(resumes, jds)
        return (X_raw - self.mean_) / self.scale_

    def transform_single(self, resume: str, jd: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
        if not self.is_fitted:
            raise RuntimeError("FeaturePipeline must be fitted before transform_single().")
        res_vec = self.tfidf.transform([resume])[0]
        jd_vec = self.tfidf.transform([jd])[0]
        sim = float(np.dot(res_vec, jd_vec))
        raw_vec, meta = self._compute_pair_features(resume, jd, sim)
        scaled_vec = (raw_vec - self.mean_) / self.scale_
        return raw_vec, scaled_vec, meta
