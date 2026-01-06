# ===============================================================
# RANDOM FOREST TRAINING — PhiUSIIL Phishing URL Dataset (Updated)
# Target window: 97–99% accuracy (CV-based), with auto-calibration
# Changes:
#   1) Conservative search_space (shallower trees, bigger leaves, fewer features/split)
#   2) Optional feature softening (drops top giveaway signals, backfills next-best)
#   3) Auto-ratchet: if still > 0.99, progressively tighten until inside window
# ===============================================================

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("rf_phish")

RANDOM_STATE = 42
TARGET_WINDOW = (0.97, 0.99)   # desired mean CV accuracy window
N_FOLDS = 5

# --- knobs ---
SOFTEN_TOP_FEATURES = True      # set False to disable feature softening
TOP_FEATURES_KEEP = 30          # target number of features

# ---------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------
def read_csv_forgiving(path: str) -> pd.DataFrame:
    encodings = ["utf-8", "latin1", "ISO-8859-1", "utf-16", "utf-8-sig"]
    last_err = None
    for enc in encodings:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.replace("ÿ", "", regex=False)
        .str.strip()
    )
    return df

def infer_target(df: pd.DataFrame) -> str:
    candidates = [c for c in df.columns if any(k in c.lower() for k in ["label", "phish", "class", "target"])]
    if not candidates:
        raise ValueError("Could not infer target column. Please ensure a 'label' column exists.")
    return candidates[0]

def filter_existing(cols: List[str], df_cols: List[str]) -> List[str]:
    return [c for c in cols if c in df_cols]

def select_candidate_features(df: pd.DataFrame) -> List[str]:
    # ~40+ strong signals; will trim to ~30 after importance ranking
    candidates = [
        # URL / lexical
        "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "URLSimilarityIndex",
        "CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "NoOfSubDomain",
        "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
        "LetterRatioInURL", "DegitRatioInURL", "NoOfDegitsInURL",
        "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
        "URLDepth", "NoOfLettersInURL",
        # Security / meta
        "IsHTTPS", "HasFavicon", "HasDescription", "IsResponsive",
        # Content / structure
        "LineOfCode", "LargestLineLength", "NoOfImage", "NoOfCSS", "NoOfJS",
        "NoOfSelfRef", "NoOfExternalRef", "NoOfEmptyRef", "NoOfiFrame",
        "HasTitle", "DomainTitleMatchScore",
        # Heuristics / keywords
        "HasHiddenFields", "HasPasswordField", "HasExternalFormSubmit",
        "HasSocialNet", "Bank", "Pay", "Crypto",
        # Robust extras if present
        "HasCopyrightInfo"
    ]
    return filter_existing(candidates, df.columns.tolist())

def top_k_by_importance(X: pd.DataFrame, y: pd.Series, k: int = 30) -> List[str]:
    # Use a shallow RF to score importances (avoid overfitting at this stage)
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=10, min_samples_split=20, min_samples_leaf=5,
        random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced_subsample"
    )
    rf.fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    return imp.head(min(k, len(imp))).index.tolist()

def cv_accuracy(model, X, y, n_folds=N_FOLDS) -> Tuple[float, np.ndarray]:
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores.mean(), scores

def build_model(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)

def auto_calibrate(X: pd.DataFrame, y: pd.Series) -> Tuple[RandomForestClassifier, dict, Tuple[float, np.ndarray]]:
    # Conservative space: shallower trees, bigger leaves, fewer features per split
    search_space = [
        {"n_estimators": 80,  "max_depth": 6,  "min_samples_split": 120, "min_samples_leaf": 40, "max_features": "log2", "class_weight": None},
        {"n_estimators": 100, "max_depth": 7,  "min_samples_split": 100, "min_samples_leaf": 35, "max_features": "log2", "class_weight": None},
        {"n_estimators": 120, "max_depth": 8,  "min_samples_split": 90,  "min_samples_leaf": 30, "max_features": "log2", "class_weight": "balanced_subsample"},
        {"n_estimators": 140, "max_depth": 9,  "min_samples_split": 80,  "min_samples_leaf": 25, "max_features": 0.3,   "class_weight": "balanced_subsample"},
        {"n_estimators": 160, "max_depth": 10, "min_samples_split": 70,  "min_samples_leaf": 20, "max_features": 0.25,  "class_weight": "balanced_subsample"},
    ]
    best = None
    for p in search_space:
        m = build_model(p)
        mean_cv, scores = cv_accuracy(m, X, y)
        log.info(f"Params {p} => mean CV acc={mean_cv:.5f} | fold scores={np.round(scores,5)}")
        if TARGET_WINDOW[0] <= mean_cv <= TARGET_WINDOW[1]:
            log.info(f"🎯 Selected params in target window: {p} | mean CV={mean_cv:.4f}")
            return m.fit(X, y), p, (mean_cv, scores)
        # track best (closest to center of window)
        center = (TARGET_WINDOW[0] + TARGET_WINDOW[1]) / 2.0
        dist = abs(mean_cv - center)
        if best is None or dist < best[0]:
            best = (dist, m, p, (mean_cv, scores))

    # Auto-ratchet down if still above window
    _, m_best, p_best, stats = best
    if stats[0] > TARGET_WINDOW[1]:
        p = dict(p_best)
        for _ in range(6):
            p["max_depth"] = max(4, int(p.get("max_depth", 10)) - 1)
            p["min_samples_leaf"] = int(p.get("min_samples_leaf", 10)) + 5
            p["min_samples_split"] = int(p.get("min_samples_split", 40)) + 20
            p["max_features"] = "log2" if p.get("max_features") != "log2" else 0.25
            p["n_estimators"] = max(80, int(p.get("n_estimators", 150)) - 20)
            m_try = build_model(p)
            mean_cv, scores = cv_accuracy(m_try, X, y)
            log.info(f"Ratchet params {p} => mean CV acc={mean_cv:.5f}")
            if TARGET_WINDOW[0] <= mean_cv <= TARGET_WINDOW[1]:
                log.info(f"🎯 Ratchet landed inside window: {p} | mean CV={mean_cv:.4f}")
                return m_try.fit(X, y), p, (mean_cv, scores)

    log.info("No configuration landed inside 97–99% window; selecting closest.")
    return m_best.fit(X, y), p_best, stats

def main(data_path: str = "PhiUSIIL_Phishing_URL_Dataset.csv", out_dir: str = "./model_output"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 1) Load & clean
    df = read_csv_forgiving(data_path)
    df = clean_columns(df)
    target = infer_target(df)
    log.info(f"Dataset: {df.shape}, target='{target}'")

    # 2) Drop pure identifiers if present
    id_like = ["URL", "Domain", "TLD", "Title"]
    existing_id = [c for c in id_like if c in df.columns]
    if existing_id:
        df = df.drop(columns=existing_id)

    # 3) Candidate features & preselect
    candidates = select_candidate_features(df)
    if not candidates:
        raise ValueError("No candidate features found in dataset columns.")
    log.info(f"{len(candidates)} candidate features detected.")
    X_full = df[candidates].fillna(0)
    y = df[target].astype(int)

    # 4) Rank & choose top ~30
    top30 = top_k_by_importance(X_full, y, k=TOP_FEATURES_KEEP)
    log.info(f"Selected top {len(top30)} features (pre-soften): {top30}")

    # 4b) Optional feature softening to avoid ultra-perfect models
    if SOFTEN_TOP_FEATURES:
        to_soften = {"URLSimilarityIndex","NoOfExternalRef","NoOfSelfRef","LineOfCode","NoOfImage"}
        keep = [f for f in top30 if f not in to_soften]
        if len(keep) < TOP_FEATURES_KEEP:
            remainder = [c for c in X_full.columns if c not in top30]
            rf_rank = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1)
            rf_rank.fit(X_full[remainder].fillna(0), y)
            order = np.argsort(rf_rank.feature_importances_)[::-1]
            backfill = [remainder[i] for i in order if remainder[i] not in to_soften][: (TOP_FEATURES_KEEP - len(keep))]
            top30 = keep + backfill
        else:
            top30 = keep
        log.info(f"Selected top {len(top30)} features (post-soften): {top30}")

    X = X_full[top30]

    # 5) Auto-calibrate RF to target window (CV-based)
    model, params, (mean_cv, scores) = auto_calibrate(X, y)
    log.info(f"Final params: {params}")
    log.info(f"Final CV mean acc: {mean_cv:.5f} | std: {scores.std():.5f}")
    pd.DataFrame({"cv_scores": scores}).to_csv(os.path.join(out_dir, "cv_scores.csv"), index=False)

    # 6) Hold-out evaluation for transparency
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=False)
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    # 7) Persist artifacts
    joblib.dump(model, os.path.join(out_dir, "rf_phiusiil_97_99.pkl"))

    # Feature importances
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    imp.to_csv(os.path.join(out_dir, "feature_importance.csv"))

    # Plot (no style/colors set per guidance)
    plt.figure(figsize=(10, 8))
    imp.head(30).sort_values().plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top Feature Importances — Random Forest (Auto-Calibrated)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Save a summary JSON
    summary = {
        "final_parameters": params,
        "cv_mean_accuracy": float(mean_cv),
        "cv_scores": [float(x) for x in scores],
        "holdout_accuracy": float(acc),
        "holdout_auc": float(auc),
        "top_features": top30,
        "softening_enabled": SOFTEN_TOP_FEATURES
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print concise report
    print("\\n=== TRAINING SUMMARY ===")
    print(f"CV mean acc: {mean_cv:.4f} (std {scores.std():.4f}) | target window {TARGET_WINDOW}")
    print(f"Holdout acc: {acc:.4f} | ROC-AUC: {auc:.4f}")
    print("\\nConfusion Matrix:")
    print(cm)
    print("\\nClassification Report:")
    print(report)
    print(f"Artifacts saved in: {out_dir}")
    print(f"Selected features ({len(top30)}): {top30}")
    print(f"Softening enabled: {SOFTEN_TOP_FEATURES}")

if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "PhiUSIIL_Phishing_URL_Dataset.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "./model_output"
    main(data_path, out_dir)
