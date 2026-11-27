"""
02_eda_and_visualizations.py
Audits and cleans the raw dataset, performs exploratory data analysis,
and generates 5+ publication-quality visualizations in figures/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.extractor import parse_job_description, parse_resume

DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def main():
    raw_path = os.path.join(DATA_DIR, "dataset_raw.csv")
    df_raw = pd.read_csv(raw_path)
    print(f"Raw dataset rows: {len(df_raw)}")

    # 1. Data Quality Audit & Cleaning
    n_dups = df_raw.duplicated(subset=["resume_text", "job_description"]).sum()
    n_nulls = df_raw[["resume_text", "job_description", "suitability_label"]].isnull().sum().to_dict()
    print(f"Exact duplicate pairs detected: {n_dups}")
    print(f"Missing critical fields: {n_nulls}")

    df = df_raw.drop_duplicates(subset=["resume_text", "job_description"]).reset_index(drop=True)
    print(f"Cleaned dataset rows: {len(df)}")

    # Extract parsed features for EDA (not fitting any learned parameters here -> no leakage)
    parsed_rows = []
    for _, row in df.iterrows():
        jd = parse_job_description(row["job_description"])
        res = parse_resume(row["resume_text"])

        mand_set = set(jd["mandatory_skills"])
        cand_set = set(res["skills"])
        mand_recall = len(mand_set & cand_set) / max(1, len(mand_set))

        req_exp = jd["req_exp"] if jd["req_exp"] is not None else 0.0
        cand_exp = res["cand_exp"]
        exp_gap = (cand_exp - req_exp) if cand_exp is not None else np.nan

        parsed_rows.append({
            "mand_recall": mand_recall,
            "pref_recall": len(set(jd["preferred_skills"]) & cand_set) / max(1, len(jd["preferred_skills"])),
            "cand_exp_extracted": cand_exp,
            "exp_gap": exp_gap,
            "exp_missing": int(cand_exp is None),
            "deg_missing": int(res["deg_level"] == 0),
            "cand_deg_level": res["deg_level"],
            "word_count": res["word_count"],
            "buzz_count": res["buzz_count"],
            "buzz_ratio": (res["buzz_count"] / max(1, res["word_count"])) * 100.0,
            "domain_match": int(jd["domain"] == res["domain"]),
            "n_cand_skills": len(cand_set),
        })

    df_eda = pd.concat([df, pd.DataFrame(parsed_rows)], axis=1)
    clean_path = os.path.join(DATA_DIR, "dataset_clean.csv")
    df_eda.to_csv(clean_path, index=False)

    # Print quantitative findings for documentation
    print("\n--- EDA Quantitative Findings ---")
    print("Label counts:\n", df_eda["suitability_label"].value_counts())
    print("\nMean metrics by Suitability Label:")
    print(df_eda.groupby("suitability_label")[["true_score", "mand_recall", "pref_recall", "word_count", "buzz_ratio", "domain_match"]].mean().round(3))
    print("\nMean metrics by Archetype:")
    print(df_eda.groupby("archetype")[["true_score", "mand_recall", "word_count", "buzz_ratio"]].mean().round(3))

    corr_cols = ["true_score", "mand_recall", "pref_recall", "exp_gap", "word_count", "buzz_ratio", "domain_match", "cand_deg_level", "n_cand_skills"]
    corr = df_eda[corr_cols].corr()
    print("\nCorrelations with true_score:")
    print(corr["true_score"].sort_values(ascending=False).round(3))

    # --- Visualization 1: Class Distribution & Score Distribution by Job Category ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    order = ["Unsuitable", "Partially Suitable", "Suitable"]
    palette = {"Unsuitable": "#d9534f", "Partially Suitable": "#f0ad4e", "Suitable": "#5cb85c"}

    sns.countplot(data=df_eda, x="suitability_label", order=order, hue="suitability_label", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Finding 1a: Suitability Class Imbalance (N=1,800)")
    axes[0].set_xlabel("Suitability Class")
    axes[0].set_ylabel("Candidate-Job Pairs")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha="center", va="bottom", fontsize=9, fontweight="bold")

    sns.boxplot(data=df_eda, x="job_category", y="true_score", hue="suitability_label", hue_order=order, palette=palette, ax=axes[1])
    axes[1].set_title("Finding 1b: Ground-Truth Score Distribution Across Job Categories")
    axes[1].set_xlabel("Job Category")
    axes[1].set_ylabel("True Suitability Score (0-100)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(title="Suitability", loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_class_and_category_distribution.png"))
    plt.close()

    # --- Visualization 2: Mandatory Skill Recall vs. Score (with Domain Mismatch Highlighted) ---
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.scatterplot(
        data=df_eda, x="mand_recall", y="true_score",
        hue="domain_match", style="suitability_label",
        palette={0: "#e74c3c", 1: "#2980b9"}, alpha=0.65, s=45, ax=ax
    )
    ax.set_title("Finding 2: Mandatory Skill Recall Drives Suitability, Moderated by Domain Alignment")
    ax.set_xlabel("Mandatory Skill Recall (0.0 - 1.0)")
    ax.set_ylabel("True Suitability Score (0 - 100)")
    ax.axhline(70, color="#27ae60", linestyle="--", linewidth=1, label="Suitable Threshold (70)")
    ax.axhline(42, color="#e67e22", linestyle="--", linewidth=1, label="Partially Suitable Threshold (42)")
    ax.legend(title="Domain Match (1=Same) / Label", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_mandatory_recall_vs_score.png"))
    plt.close()

    # --- Visualization 3: Spurious Correlation / Keyword Stuffing Trap ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df_eda, x="suitability_label", y="word_count", order=order, hue="suitability_label", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Finding 3a: Resume Word Count Does NOT Predict Suitability")
    axes[0].set_xlabel("Suitability Class")
    axes[0].set_ylabel("Resume Word Count")

    arch_subset = df_eda[df_eda["archetype"].isin(["strong_match", "partial_skill_gap", "keyword_stuffer", "overqualified_mismatch"])]
    sns.scatterplot(data=arch_subset, x="buzz_ratio", y="true_score", hue="archetype", alpha=0.75, s=55, ax=axes[1])
    axes[1].set_title("Finding 3b: Keyword Stuffing Anomaly (High Buzzword Density, Low Score)")
    axes[1].set_xlabel("Buzzword Density (Buzzwords per 100 Words)")
    axes[1].set_ylabel("True Suitability Score (0 - 100)")
    axes[1].legend(title="Candidate Archetype", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_keyword_stuffing_anomaly.png"))
    plt.close()

    # --- Visualization 4: Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Finding 4: Feature Correlation Matrix (Highlighting Weak/Misleading Predictors)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_correlation_heatmap.png"))
    plt.close()

    # --- Visualization 5: Missing Info vs. Overqualification & Experience Gap ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(data=df_eda.dropna(subset=["exp_gap"]), x="exp_gap", y="true_score", hue="suitability_label", hue_order=order, palette=palette, alpha=0.65, ax=axes[0])
    axes[0].axvline(0, color="black", linestyle=":", linewidth=1)
    axes[0].set_title("Finding 5a: Experience Gap vs. Suitability (Including Overqualified Outliers)")
    axes[0].set_xlabel("Experience Gap (Candidate - Required Years)")
    axes[0].set_ylabel("True Suitability Score (0 - 100)")

    df_eda["info_status"] = np.where(
        (df_eda["exp_missing"] == 1) | (df_eda["deg_missing"] == 1),
        "Missing Exp/Degree",
        "Complete Info"
    )
    sns.boxplot(data=df_eda, x="info_status", y="true_score", hue="suitability_label", hue_order=order, palette=palette, ax=axes[1])
    axes[1].set_title("Finding 5b: Impact of Missing Resume Information on Suitability")
    axes[1].set_xlabel("Information Completeness")
    axes[1].set_ylabel("True Suitability Score (0 - 100)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_experience_gap_and_missing_info.png"))
    plt.close()

    print(f"\nSaved 5 EDA visualizations to {FIG_DIR}")


if __name__ == "__main__":
    main()
