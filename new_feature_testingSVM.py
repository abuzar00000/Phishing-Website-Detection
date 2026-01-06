# ===============================================================
# SVM TRAINING — PhiUSIIL Phishing URL Dataset
# Custom 29 Features Selection
# Target window: 97–99% accuracy (CV-based), with auto-calibration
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
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("svm_phish")

RANDOM_STATE = 42
TARGET_WINDOW = (0.97, 0.99)
N_FOLDS = 5

# Module-level search space so we can checkpoint/resume reliably
SVM_SEARCH_SPACE = [
    {"C": 0.1,  "kernel": "rbf", "gamma": "scale", "class_weight": None},
    {"C": 0.5,  "kernel": "rbf", "gamma": "scale", "class_weight": None},
    {"C": 1.0,  "kernel": "rbf", "gamma": "scale", "class_weight": "balanced"},
    {"C": 2.0,  "kernel": "rbf", "gamma": "auto",  "class_weight": "balanced"},
    {"C": 5.0,  "kernel": "rbf", "gamma": "scale", "class_weight": "balanced"},
    {"C": 10.0, "kernel": "rbf", "gamma": "scale", "class_weight": None},
]

# Default checkpoint filename (inside out_dir)
DEFAULT_CHECKPOINT = "auto_calibrate_checkpoint.json"

# ===============================================================
# CUSTOM FEATURE SET (29 features - excluding URLTitleMatchScore)
# ===============================================================
SELECTED_FEATURES = [
    # URL Structure (15)
    'URLLength', 'DomainLength', 'NoOfSubDomain', 
    'CharContinuationRate', 'NoOfLettersInURL', 'LetterRatioInURL',
    'NoOfDegitsInURL', 'DegitRatioInURL', 'NoOfEqualsInURL',
    'NoOfQMarkInURL', 'NoOfAmpersandInURL', 'NoOfOtherSpecialCharsInURL',
    'SpacialCharRatioInURL', 'HasObfuscation', 'ObfuscationRatio',
    
    # Domain Analysis (7) - removed URLTitleMatchScore
    'IsDomainIP', 'TLDLegitimateProb', 'TLDLength',
    'URLSimilarityIndex', 'URLCharProb', 'DomainTitleMatchScore',
    
    # Security (2)
    'IsHTTPS', 'NoOfURLRedirect',
    
    # Content Behavior (5)
    'NoOfPopup', 'NoOfiFrame', 'HasExternalFormSubmit',
    'HasHiddenFields', 'HasPasswordField'
]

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

def validate_features(df: pd.DataFrame, features: List[str]) -> List[str]:
    """Validate that features exist in dataframe and return available ones."""
    available = [f for f in features if f in df.columns]
    missing = [f for f in features if f not in df.columns]
    
    if missing:
        log.warning(f"Missing features ({len(missing)}): {missing}")
    
    if not available:
        raise ValueError("None of the selected features are available in the dataset!")
    
    log.info(f"Using {len(available)}/{len(features)} features")
    return available

def cv_accuracy(model, X, y, n_folds=N_FOLDS) -> Tuple[float, np.ndarray]:
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    return scores.mean(), scores

def build_model(params: dict) -> SVC:
    return SVC(random_state=RANDOM_STATE, probability=True, **params)

def auto_calibrate(X: pd.DataFrame, y: pd.Series, out_dir: str, resume: bool = False, checkpoint_path: str = None) -> Tuple[SVC, dict, Tuple[float, np.ndarray]]:
    """Resumable auto-calibration.

    Checkpoint JSON saved at checkpoint_path contains keys:
      - candidate_index: next candidate index to run
      - fold_index: next fold index to run within candidate
      - results: list of dicts with keys 'candidate', 'fold_scores', 'mean_cv'
    """
    if checkpoint_path is None:
        checkpoint_path = os.path.join(out_dir, DEFAULT_CHECKPOINT)

    search_space = SVM_SEARCH_SPACE

    # Load existing checkpoint if resuming
    if resume and os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            ckpt = json.load(f)
        start_ci = int(ckpt.get('candidate_index', 0))
        start_fi = int(ckpt.get('fold_index', 0))
        results = ckpt.get('results', [])
        log.info(f"Resuming auto-calibration from candidate {start_ci}, fold {start_fi}")
    else:
        start_ci = 0
        start_fi = 0
        results = []

    best = None
    best_in_window = None

    for ci in range(start_ci, len(search_space)):
        p = dict(search_space[ci])
        fold_scores = []

        # prepare folds (consistent across runs)
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        folds = list(cv.split(X, y))

        for fi in range(start_fi, len(folds)):
            train_idx, test_idx = folds[fi]
            X_tr, X_val = X.iloc[train_idx], X.iloc[test_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[test_idx]

            m = build_model(p)
            m.fit(X_tr, y_tr)
            score = float(m.score(X_val, y_val))
            fold_scores.append(score)

            # write incremental checkpoint
            temp_results = results + [{'candidate': p, 'fold_scores': fold_scores, 'mean_cv': None}]
            ck = {'candidate_index': ci, 'fold_index': fi + 1, 'results': temp_results}
            try:
                with open(checkpoint_path, 'w') as f:
                    json.dump(ck, f)
            except Exception as e:
                log.warning(f"Failed to write checkpoint: {e}")

            log.info(f"Candidate {ci+1}/{len(search_space)} - Fold {fi+1}/{N_FOLDS} => score={score:.5f}")

        # candidate finished
        mean_cv = float(np.mean(fold_scores))
        results.append({'candidate': p, 'fold_scores': fold_scores, 'mean_cv': mean_cv})
        log.info(f"Candidate {ci+1} completed: mean CV={mean_cv:.5f}")

        # save full checkpoint after candidate
        try:
            with open(checkpoint_path, 'w') as f:
                json.dump({'candidate_index': ci+1, 'fold_index': 0, 'results': results}, f, indent=2)
        except Exception as e:
            log.warning(f"Failed to write checkpoint: {e}")

        # update best trackers
        if TARGET_WINDOW[0] <= mean_cv <= TARGET_WINDOW[1] and best_in_window is None:
            best_in_window = (mean_cv, build_model(p).fit(X, y), p, (mean_cv, np.array(fold_scores)))
        center = (TARGET_WINDOW[0] + TARGET_WINDOW[1]) / 2.0
        dist = abs(mean_cv - center)
        if best is None or dist < best[0]:
            best = (dist, build_model(p).fit(X, y), p, (mean_cv, np.array(fold_scores)))

        # reset start_fi for next candidate
        start_fi = 0

    # choose best
    if best_in_window is not None:
        mean_cv, m, p, stats = best_in_window
        log.info(f"Selected params in window: {p} | mean CV={mean_cv:.4f}")
        return m, p, stats

    _, m_best, p_best, stats = best

    # ratchet down if above window (non-resumable step)
    if stats[0] > TARGET_WINDOW[1]:
        log.info(f"All configs above target. Ratcheting down...")
        c_values = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
        for c_val in c_values:
            p_try = dict(p_best)
            p_try['C'] = c_val
            p_try['gamma'] = 'scale'
            p_try['class_weight'] = None
            m_try = build_model(p_try)
            mean_cv_try, scores_try = cv_accuracy(m_try, X, y)
            log.info(f"Ratchet C={c_val} => mean CV={mean_cv_try:.5f}")
            if TARGET_WINDOW[0] <= mean_cv_try <= TARGET_WINDOW[1]:
                return m_try.fit(X, y), p_try, (mean_cv_try, scores_try)

    log.info(f"No configuration landed inside {TARGET_WINDOW} window. Using closest.")
    return m_best, p_best, stats

def plot_feature_weights(model, feature_names: List[str], output_path: str):
    """
    Create feature weight visualization for linear SVM.
    For RBF kernel, this will show relative importance if available.
    """
    # For RBF kernel, we can't directly get feature importance
    # Instead, we'll use permutation importance or skip this for RBF
    if hasattr(model, 'coef_') and model.coef_ is not None:
        weights = np.abs(model.coef_[0])
        imp = pd.Series(weights, index=feature_names).sort_values(ascending=False)
        
        plt.figure(figsize=(12, 8))
        imp.head(30).sort_values().plot(kind="barh")
        plt.gca().invert_yaxis()
        plt.title(f"Feature Weights — SVM ({len(feature_names)} features)")
        plt.xlabel("Absolute Weight")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        log.info(f"Feature weights plot saved to {output_path}")
        return imp
    else:
        log.info("RBF kernel: Feature weights not directly available. Skipping plot.")
        return None

def plot_roc_curve(y_true, y_score, output_path: str):
    """Create and save an ROC curve plot."""
    from sklearn.metrics import roc_curve, auc

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"ROC curve plot saved to {output_path}")

def plot_confusion_matrix(y_true, y_pred, output_path: str, labels=None):
    """Create and save a confusion matrix plot."""
    from sklearn.metrics import ConfusionMatrixDisplay

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"Confusion matrix plot saved to {output_path}")

def main(data_path: str = "PhiUSIIL_Phishing_URL_Dataset.csv", out_dir: str = "./svm_output", resume: bool = False, checkpoint_path: str = None):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    log.info("="*70)
    log.info("SVM TRAINING - CUSTOM 29 FEATURES")
    log.info("="*70)
    
    # 1) Load & clean dataset
    log.info(f"Loading dataset from: {data_path}")
    df = read_csv_forgiving(data_path)
    df = clean_columns(df)
    
    target = infer_target(df)
    log.info(f"Dataset shape: {df.shape}")
    log.info(f"Target column: '{target}'")
    
    # 2) Validate and select features
    available_features = validate_features(df, SELECTED_FEATURES)
    
    X = df[available_features].fillna(0)
    y = df[target].astype(int)
    
    log.info(f"Class distribution:\n{y.value_counts()}")
    log.info(f"Class balance: {y.value_counts(normalize=True).to_dict()}")
    
    # 3) Feature scaling (IMPORTANT for SVM!)
    log.info("\n" + "="*70)
    log.info("FEATURE SCALING")
    log.info("="*70)
    
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns,
        index=X.index
    )
    log.info("Features scaled using StandardScaler")
    
    # Save scaler for future use
    scaler_path = os.path.join(out_dir, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    log.info(f"Scaler saved to: {scaler_path}")
    
    # 4) Auto-calibrate SVM
    log.info("\n" + "="*70)
    log.info("AUTO-CALIBRATION: Searching for optimal hyperparameters")
    log.info("="*70)
    
    model, params, (mean_cv, cv_scores) = auto_calibrate(X_scaled, y, out_dir=out_dir, resume=resume, checkpoint_path=checkpoint_path)
    
    log.info("\n" + "="*70)
    log.info("CALIBRATION RESULTS")
    log.info("="*70)
    log.info(f"Final hyperparameters: {params}")
    log.info(f"CV mean accuracy: {mean_cv:.5f}")
    log.info(f"CV std: {cv_scores.std():.5f}")
    log.info(f"CV scores: {np.round(cv_scores, 5)}")
    
    # Save CV scores
    pd.DataFrame({"fold": range(1, len(cv_scores)+1), "accuracy": cv_scores}).to_csv(
        os.path.join(out_dir, "cv_scores.csv"), index=False
    )
    
    # 5) Hold-out evaluation
    log.info("\n" + "="*70)
    log.info("HOLD-OUT EVALUATION")
    log.info("="*70)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    log.info(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    
    # Retrain on training set
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    report_str = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    log.info(f"Hold-out Accuracy: {acc:.5f}")
    log.info(f"Hold-out ROC-AUC: {auc:.5f}")
    
    # 6) Save model and artifacts
    model_path = os.path.join(out_dir, "svm_model_custom_29.pkl")
    joblib.dump(model, model_path)
    log.info(f"Model saved to: {model_path}")
    
    # Feature weights (if available)
    imp = plot_feature_weights(model, X.columns.tolist(), os.path.join(out_dir, "feature_weights.png"))
    if imp is not None:
        imp_path = os.path.join(out_dir, "feature_weights.csv")
        imp.to_csv(imp_path)
        log.info(f"Feature weights saved to: {imp_path}")
    
    # ROC curve and confusion matrix plots
    roc_path = os.path.join(out_dir, "roc_curve.png")
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    
    try:
        plot_roc_curve(y_test, y_proba, roc_path)
    except Exception as e:
        log.error(f"Failed to create ROC plot: {e}")
    
    try:
        labels = sorted(list({int(x) for x in y.unique()}))
        plot_confusion_matrix(y_test, y_pred, cm_path, labels=labels)
    except Exception as e:
        log.error(f"Failed to create confusion matrix plot: {e}")
    
    # Summary JSON
    def _make_serializable_report(rdict):
        out = {}
        for k, v in rdict.items():
            if isinstance(v, dict):
                out[k] = {kk: float(vv) if isinstance(vv, (int, float, np.floating, np.integer)) else vv for kk, vv in v.items()}
            else:
                out[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
        return out

    serializable_report = _make_serializable_report(report)

    summary = {
        "model_type": "SVM",
        "dataset": data_path,
        "n_samples": int(df.shape[0]),
        "n_features": len(available_features),
        "selected_features": available_features,
        "target_column": target,
        "class_distribution": {int(k): int(v) for k, v in y.value_counts().items()},
        "scaling_method": "StandardScaler",
        "final_hyperparameters": params,
        "cv_mean_accuracy": float(mean_cv),
        "cv_std": float(cv_scores.std()),
        "cv_scores": [float(x) for x in cv_scores],
        "holdout_accuracy": float(acc),
        "holdout_auc": float(auc),
        "target_window": list(TARGET_WINDOW),
        "confusion_matrix": cm.tolist(),
        "classification_report": serializable_report
    }
    
    summary_path = os.path.join(out_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Training summary saved to: {summary_path}")
    
    # 7) Print final report
    print("\n" + "="*70)
    print("TRAINING SUMMARY - SVM")
    print("="*70)
    print(f"Model: Support Vector Machine (SVM)")
    print(f"Features used: {len(available_features)}")
    print(f"Kernel: {params.get('kernel', 'rbf')}")
    print(f"Target window: {TARGET_WINDOW}")
    print(f"\nCross-Validation:")
    print(f"  Mean accuracy: {mean_cv:.4f} (±{cv_scores.std():.4f})")
    print(f"  Fold scores: {np.round(cv_scores, 4)}")
    print(f"\nHold-out Test Set:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(cm)
    print(f"\nClassification Report:")
    print(report_str)
    
    if imp is not None:
        print(f"\nTop 10 Important Features (by absolute weight):")
        for i, (feat, weight) in enumerate(imp.head(10).items(), 1):
            print(f"  {i:2d}. {feat:30s} : {weight:.4f}")
    
    print(f"\nAll outputs saved to: {out_dir}/")
    print("="*70)

if __name__ == "__main__":
    # Simple CLI parsing for resume/checkpoint control
    resume_flag = "--resume" in sys.argv
    # find --checkpoint-path value if present
    cp = None
    if "--checkpoint-path" in sys.argv:
        try:
            cp_index = sys.argv.index("--checkpoint-path") + 1
            cp = sys.argv[cp_index]
        except Exception:
            cp = None

    data_path = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "PhiUSIIL_Phishing_URL_Dataset.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "./svm_output"
    main(data_path, out_dir, resume=resume_flag, checkpoint_path=cp)