"""
03_model_training_and_evaluation.py
Trains, validates, optimizes, and evaluates:
- BaselineHeuristicModel
- LinearSuitabilityModel (L2 Multinomial Logistic Regression + Ridge)
- MLPSuitabilityModel (2-layer Neural Network with Adam + Early Stopping)
- GBDTSuitabilityModel (Gradient Boosted Decision Trees)

Performs leakage-free splitting, hyperparameter tuning on Validation,
5-fold Stratified CV, overfitting/underfitting checks, category breakdown,
and detailed error analysis on 5+ misclassified/challenging test cases.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.features import FeaturePipeline, FEATURE_NAMES
from src.models import (
    CLASS_NAMES,
    BaselineHeuristicModel,
    LinearSuitabilityModel,
    MLPSuitabilityModel,
    GBDTSuitabilityModel,
)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

LABEL_MAP = {"Unsuitable": 0, "Partially Suitable": 1, "Suitable": 2}


def stratified_split(y: np.ndarray, train_frac=0.70, val_frac=0.15, seed=42):
    rng = np.random.RandomState(seed)
    tr_idx, va_idx, te_idx = [], [], []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n = len(cls_idx)
        n_tr = int(round(n * train_frac))
        n_va = int(round(n * val_frac))
        tr_idx.extend(cls_idx[:n_tr])
        va_idx.extend(cls_idx[n_tr : n_tr + n_va])
        te_idx.extend(cls_idx[n_tr + n_va :])
    return np.array(tr_idx), np.array(va_idx), np.array(te_idx)


def compute_metrics(y_true_cls, y_pred_cls, y_true_scr, y_pred_scr):
    acc = float(np.mean(y_true_cls == y_pred_cls))
    f1s = []
    supports = []
    for c in range(3):
        tp = np.sum((y_true_cls == c) & (y_pred_cls == c))
        fp = np.sum((y_true_cls != c) & (y_pred_cls == c))
        fn = np.sum((y_true_cls == c) & (y_pred_cls != c))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        f1s.append(float(f1))
        supports.append(int(np.sum(y_true_cls == c)))

    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.sum(np.array(f1s) * np.array(supports)) / max(1, sum(supports)))
    mae = float(np.mean(np.abs(y_true_scr - y_pred_scr)))
    rmse = float(np.sqrt(np.mean((y_true_scr - y_pred_scr) ** 2)))
    ss_res = np.sum((y_true_scr - y_pred_scr) ** 2)
    ss_tot = np.sum((y_true_scr - np.mean(y_true_scr)) ** 2)
    r2 = float(1.0 - ss_res / max(1e-12, ss_tot))

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "f1_unsuitable": round(f1s[0], 4),
        "f1_partial": round(f1s[1], 4),
        "f1_suitable": round(f1s[2], 4),
        "score_mae": round(mae, 3),
        "score_rmse": round(rmse, 3),
        "score_r2": round(r2, 4),
    }


def confusion_matrix_3x3(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "dataset_clean.csv"))
    y_cls = df["suitability_label"].map(LABEL_MAP).values
    y_scr = df["true_score"].values

    tr_idx, va_idx, te_idx = stratified_split(y_cls, 0.70, 0.15, seed=42)
    print(f"Split sizes -> Train: {len(tr_idx)}, Val: {len(va_idx)}, Test: {len(te_idx)}")

    resumes = df["resume_text"].tolist()
    jds = df["job_description"].tolist()

    # Fit FeaturePipeline STRICTLY on Training split (Zero Data Leakage)
    pipe = FeaturePipeline(max_tfidf_features=800)
    pipe.fit([resumes[i] for i in tr_idx], [jds[i] for i in tr_idx])

    X_tr_raw = pipe._extract_raw_matrix([resumes[i] for i in tr_idx], [jds[i] for i in tr_idx])
    X_va_raw = pipe._extract_raw_matrix([resumes[i] for i in va_idx], [jds[i] for i in va_idx])
    X_te_raw = pipe._extract_raw_matrix([resumes[i] for i in te_idx], [jds[i] for i in te_idx])

    X_tr = (X_tr_raw - pipe.mean_) / pipe.scale_
    X_va = (X_va_raw - pipe.mean_) / pipe.scale_
    X_te = (X_te_raw - pipe.mean_) / pipe.scale_

    y_tr_c, y_va_c, y_te_c = y_cls[tr_idx], y_cls[va_idx], y_cls[te_idx]
    y_tr_s, y_va_s, y_te_s = y_scr[tr_idx], y_scr[va_idx], y_scr[te_idx]

    # -----------------------------------------------------------------------
    # 1. Baseline Model
    # -----------------------------------------------------------------------
    baseline = BaselineHeuristicModel().fit(X_tr_raw, y_tr_c, y_tr_s)

    # -----------------------------------------------------------------------
    # 2. Tune Linear Model on Validation
    # -----------------------------------------------------------------------
    best_lin, best_lin_f1 = None, -1.0
    for lam in [0.1, 1.0, 5.0, 15.0]:
        m = LinearSuitabilityModel(reg_lambda=lam, ridge_alpha=10.0).fit(X_tr, y_tr_c, y_tr_s)
        f1 = compute_metrics(y_va_c, m.predict(X_va), y_va_s, m.predict_score(X_va))["macro_f1"]
        if f1 > best_lin_f1:
            best_lin_f1, best_lin = f1, m

    # -----------------------------------------------------------------------
    # 3. Tune MLP Neural Network on Validation
    # -----------------------------------------------------------------------
    best_mlp, best_mlp_f1 = None, -1.0
    for l2 in [1e-4, 1e-3, 5e-3]:
        m = MLPSuitabilityModel(hidden1=64, hidden2=32, lr=0.005, l2_reg=l2, epochs=220, seed=42)
        m.fit(X_tr, y_tr_c, y_tr_s, X_va, y_va_c, y_va_s)
        f1 = compute_metrics(y_va_c, m.predict(X_va), y_va_s, m.predict_score(X_va))["macro_f1"]
        if f1 > best_mlp_f1:
            best_mlp_f1, best_mlp = f1, m

    # -----------------------------------------------------------------------
    # 4. Tune GBDT on Validation
    # -----------------------------------------------------------------------
    best_gbdt, best_gbdt_f1 = None, -1.0
    for depth in [3, 4]:
        for n_est in [60, 90]:
            m = GBDTSuitabilityModel(n_estimators=n_est, learning_rate=0.08, max_depth=depth, subsample=0.8, seed=42)
            m.fit(X_tr, y_tr_c, y_tr_s)
            f1 = compute_metrics(y_va_c, m.predict(X_va), y_va_s, m.predict_score(X_va))["macro_f1"]
            if f1 > best_gbdt_f1:
                best_gbdt_f1, best_gbdt = f1, m

    # -----------------------------------------------------------------------
    # Compare All Models across Train / Val / Test (Overfitting Check)
    # -----------------------------------------------------------------------
    models = {
        "Baseline (TF-IDF + Rules)": (baseline, True),
        "Logistic + Ridge (L2)": (best_lin, False),
        "MLP Neural Net (Adam)": (best_mlp, False),
        "GBDT Ensemble": (best_gbdt, False),
    }

    results = {}
    print("\n=== Model Comparison (Train / Val / Test) ===")
    for name, (mod, use_raw) in models.items():
        X1 = X_tr_raw if use_raw else X_tr
        X2 = X_va_raw if use_raw else X_va
        X3 = X_te_raw if use_raw else X_te

        tr_m = compute_metrics(y_tr_c, mod.predict(X1), y_tr_s, mod.predict_score(X1))
        va_m = compute_metrics(y_va_c, mod.predict(X2), y_va_s, mod.predict_score(X2))
        te_m = compute_metrics(y_te_c, mod.predict(X3), y_te_s, mod.predict_score(X3))
        results[name] = {"train": tr_m, "val": va_m, "test": te_m}
        print(
            f"{name:26s} | Train F1={tr_m['macro_f1']:.4f} | Val F1={va_m['macro_f1']:.4f} | "
            f"Test F1={te_m['macro_f1']:.4f} | Test Acc={te_m['accuracy']:.4f} | "
            f"Test RMSE={te_m['score_rmse']:.2f} | Test R2={te_m['score_r2']:.4f}"
        )

    # -----------------------------------------------------------------------
    # 5-Fold Stratified CV on Train+Val for Top Model (GBDT)
    # -----------------------------------------------------------------------
    tr_va_idx = np.concatenate([tr_idx, va_idx])
    rng = np.random.RandomState(42)
    folds = [[] for _ in range(5)]
    for cls in range(3):
        c_idx = tr_va_idx[y_cls[tr_va_idx] == cls]
        rng.shuffle(c_idx)
        for k, idx_val in enumerate(c_idx):
            folds[k % 5].append(idx_val)

    cv_f1s, cv_rmses = [], []
    for k in range(5):
        val_f = np.array(folds[k])
        tr_f = np.concatenate([np.array(folds[j]) for j in range(5) if j != k])
        p_cv = FeaturePipeline(max_tfidf_features=800)
        p_cv.fit([resumes[i] for i in tr_f], [jds[i] for i in tr_f])
        Xf_tr = p_cv.transform([resumes[i] for i in tr_f], [jds[i] for i in tr_f])
        Xf_va = p_cv.transform([resumes[i] for i in val_f], [jds[i] for i in val_f])
        m_cv = GBDTSuitabilityModel(
            n_estimators=best_gbdt.n_estimators,
            learning_rate=0.08,
            max_depth=best_gbdt.max_depth,
            subsample=0.8,
            seed=42,
        ).fit(Xf_tr, y_cls[tr_f], y_scr[tr_f])
        m_res = compute_metrics(y_cls[val_f], m_cv.predict(Xf_va), y_scr[val_f], m_cv.predict_score(Xf_va))
        cv_f1s.append(m_res["macro_f1"])
        cv_rmses.append(m_res["score_rmse"])

    print(f"\n5-Fold CV (GBDT) -> Macro-F1: {np.mean(cv_f1s):.4f} +/- {np.std(cv_f1s):.4f} | RMSE: {np.mean(cv_rmses):.3f} +/- {np.std(cv_rmses):.3f}")

    # Select Final Model (GBDT if >= MLP on Val, else MLP)
    final_name = "GBDT Ensemble" if results["GBDT Ensemble"]["val"]["macro_f1"] >= results["MLP Neural Net (Adam)"]["val"]["macro_f1"] else "MLP Neural Net (Adam)"
    final_model = models[final_name][0]
    print(f"\nSelected Final Model: {final_name}")

    # Save trained pipeline + model
    artifact_path = os.path.join(MODEL_DIR, "trained_model.pkl")
    with open(artifact_path, "wb") as f:
        pickle.dump({"pipeline": pipe, "model": final_model, "model_name": final_name}, f)
    print(f"Saved model artifact to {artifact_path}")

    # -----------------------------------------------------------------------
    # Part E: Error Analysis on Test Set
    # -----------------------------------------------------------------------
    y_te_pred_c = final_model.predict(X_te)
    y_te_pred_s = final_model.predict_score(X_te)
    cm = confusion_matrix_3x3(y_te_c, y_te_pred_c)

    df_test = df.iloc[te_idx].copy().reset_index(drop=True)
    df_test["pred_label"] = [CLASS_NAMES[c] for c in y_te_pred_c]
    df_test["pred_score"] = np.round(y_te_pred_s, 2)
    df_test["correct"] = (df_test["suitability_label"] == df_test["pred_label"])
    df_test["abs_score_err"] = np.abs(df_test["true_score"] - df_test["pred_score"])

    print("\n--- Performance Across Job Categories (Test Set) ---")
    cat_perf = df_test.groupby("job_category").agg(
        count=("correct", "count"),
        accuracy=("correct", "mean"),
        mae=("abs_score_err", "mean"),
    ).round(3)
    print(cat_perf)

    print("\n--- Performance Across Candidate Archetypes (Test Set) ---")
    arch_perf = df_test.groupby("archetype").agg(
        count=("correct", "count"),
        accuracy=("correct", "mean"),
        mae=("abs_score_err", "mean"),
    ).round(3)
    print(arch_perf)

    # Extract at least 5 incorrect or challenging cases
    errors_df = df_test[~df_test["correct"]].sort_values("abs_score_err", ascending=False)
    challenging_cases = []
    for _, row in errors_df.head(6).iterrows():
        challenging_cases.append({
            "pair_id": row["pair_id"],
            "job_category": row["job_category"],
            "job_title": row["job_title"],
            "archetype": row["archetype"],
            "true_label": row["suitability_label"],
            "pred_label": row["pred_label"],
            "true_score": float(row["true_score"]),
            "pred_score": float(row["pred_score"]),
            "resume_snippet": row["resume_text"][:220].replace("\n", " "),
        })
    print(f"\nTotal test misclassifications: {len(errors_df)} / {len(df_test)}")
    for idx_e, ec in enumerate(challenging_cases, 1):
        print(f"Error Case {idx_e}: [{ec['job_category']} | {ec['archetype']}] True={ec['true_label']} ({ec['true_score']}) vs Pred={ec['pred_label']} ({ec['pred_score']})")

    # Save JSON summary
    summary = {
        "split_sizes": {"train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
        "model_comparison": results,
        "cv_5fold_gbdt": {
            "macro_f1_mean": round(float(np.mean(cv_f1s)), 4),
            "macro_f1_std": round(float(np.std(cv_f1s)), 4),
            "rmse_mean": round(float(np.mean(cv_rmses)), 3),
            "rmse_std": round(float(np.std(cv_rmses)), 3),
        },
        "final_model": final_name,
        "confusion_matrix": cm.tolist(),
        "category_performance": cat_perf.to_dict(orient="index"),
        "archetype_performance": arch_perf.to_dict(orient="index"),
        "error_cases": challenging_cases,
    }
    with open(os.path.join(MODEL_DIR, "evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # -----------------------------------------------------------------------
    # Visualizations 6, 7, 8
    # -----------------------------------------------------------------------
    # Fig 6: Model Comparison & MLP Learning Curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    m_names = list(results.keys())
    tr_f1s = [results[k]["train"]["macro_f1"] for k in m_names]
    te_f1s = [results[k]["test"]["macro_f1"] for k in m_names]
    x = np.arange(len(m_names))
    w = 0.35
    axes[0].bar(x - w / 2, tr_f1s, w, label="Train Macro-F1", color="#3498db")
    axes[0].bar(x + w / 2, te_f1s, w, label="Test Macro-F1", color="#2ecc71")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Baseline", "Logistic+Ridge", "MLP Net", "GBDT"], rotation=15)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Macro-F1 Score")
    axes[0].set_title("Model Comparison: Train vs. Test Macro-F1")
    axes[0].legend()
    for i, (v1, v2) in enumerate(zip(tr_f1s, te_f1s)):
        axes[0].text(i - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", fontsize=8)
        axes[0].text(i + w / 2, v2 + 0.015, f"{v2:.2f}", ha="center", fontsize=8)

    axes[1].plot(best_mlp.history["train_loss"], label="Train Loss", color="#2980b9")
    axes[1].plot(best_mlp.history["val_loss"], label="Validation Loss", color="#e67e22")
    axes[1].set_title("MLP Training vs. Validation Loss (Early Stopping)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Combined CE + MSE Loss")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_model_comparison_and_learning_curves.png"))
    plt.close()

    # Fig 7: Confusion Matrix & Score Residual Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
    axes[0].set_title(f"Test Confusion Matrix ({final_name})")
    axes[0].set_xlabel("Predicted Suitability")
    axes[0].set_ylabel("True Suitability")

    axes[1].scatter(y_te_s, y_te_pred_s, alpha=0.55, color="#34495e", s=35)
    axes[1].plot([0, 100], [0, 100], "r--", linewidth=1.2, label="Ideal y=x")
    axes[1].set_title(f"Predicted vs. True Score (Test R2={results[final_name]['test']['score_r2']:.3f})")
    axes[1].set_xlabel("True Score (0-100)")
    axes[1].set_ylabel("Predicted Score (0-100)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_confusion_matrix_and_residuals.png"))
    plt.close()

    # Fig 8: Feature Importance & Category Performance
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    imp = best_gbdt.feature_importances_
    order_idx = np.argsort(imp)[::-1][:10]
    axes[0].barh([FEATURE_NAMES[i] for i in order_idx][::-1], imp[order_idx][::-1], color="#16a085")
    axes[0].set_title("Top 10 Features by GBDT Split Importance")
    axes[0].set_xlabel("Normalized Importance")

    cats = list(cat_perf.index)
    accs = cat_perf["accuracy"].values
    axes[1].barh(cats, accs, color="#8e44ad")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_title("Test Accuracy Across Job Categories")
    axes[1].set_xlabel("Classification Accuracy")
    for i, v in enumerate(accs):
        axes[1].text(v + 0.015, i, f"{v:.1%}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_feature_importance_and_category_performance.png"))
    plt.close()

    print(f"Saved evaluation visualizations to {FIG_DIR}")


if __name__ == "__main__":
    main()
