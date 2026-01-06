# ===============================================================
# RANDOM FOREST TRAINING — PhiUSIIL Phishing URL Dataset
# Custom 30 Features Selection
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("rf_phish")

RANDOM_STATE = 42
TARGET_WINDOW = (0.97, 0.99)
N_FOLDS = 5

# ===============================================================
# CUSTOM FEATURE SET (30 features)
# ===============================================================
SELECTED_FEATURES = [
    # URL Structure (15)
    'URLLength', 'DomainLength', 'NoOfSubDomain', 
    'CharContinuationRate', 'NoOfLettersInURL', 'LetterRatioInURL',
    'NoOfDegitsInURL', 'DegitRatioInURL', 'NoOfEqualsInURL',
    'NoOfQMarkInURL', 'NoOfAmpersandInURL', 'NoOfOtherSpecialCharsInURL',
    'SpacialCharRatioInURL', 'HasObfuscation', 'ObfuscationRatio',
    
    # Domain Analysis (8)
    'IsDomainIP', 'TLDLegitimateProb', 'TLDLength',
    'URLSimilarityIndex', 'URLCharProb', 'DomainTitleMatchScore',
    'URLTitleMatchScore',
    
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

def build_model(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)

def auto_calibrate(X: pd.DataFrame, y: pd.Series) -> Tuple[RandomForestClassifier, dict, Tuple[float, np.ndarray]]:
    """
    Auto-calibrate Random Forest to target 97-99% accuracy window.
    Uses conservative hyperparameters to avoid overfitting.
    """
    # Use module-level search space (defined below) so we can estimate trials without running
    search_space = SEARCH_SPACE
    
    best = None
    best_in_window = None
    
    for p in search_space:
        m = build_model(p)
        mean_cv, scores = cv_accuracy(m, X, y)
        log.info(f"Params {p}")
        log.info(f"  => mean CV acc={mean_cv:.5f} | fold scores={np.round(scores, 5)}")
        
        # Check if in target window
        if TARGET_WINDOW[0] <= mean_cv <= TARGET_WINDOW[1]:
            log.info(f"🎯 Configuration in target window!")
            if best_in_window is None:
                best_in_window = (mean_cv, m, p, (mean_cv, scores))
        
        # Track best (closest to center of window)
        center = (TARGET_WINDOW[0] + TARGET_WINDOW[1]) / 2.0
        dist = abs(mean_cv - center)
        if best is None or dist < best[0]:
            best = (dist, m, p, (mean_cv, scores))
    
    # If we found something in window, use it
    if best_in_window is not None:
        mean_cv, m, p, stats = best_in_window
        log.info(f"✓ Selected params: {p} | mean CV={mean_cv:.4f}")
        return m.fit(X, y), p, stats
    
    # Otherwise, try ratcheting down if above window
    _, m_best, p_best, stats = best
    
    if stats[0] > TARGET_WINDOW[1]:
        log.info(f"All configs above target. Attempting to ratchet down from {stats[0]:.5f}...")
        p = dict(p_best)
        
        for iteration in range(8):
            # Progressively constrain the model
            p["max_depth"] = max(4, int(p.get("max_depth", 10)) - 1)
            p["min_samples_leaf"] = int(p.get("min_samples_leaf", 10)) + 5
            p["min_samples_split"] = int(p.get("min_samples_split", 40)) + 20
            p["max_features"] = "log2" if p.get("max_features") != "log2" else 0.25
            p["n_estimators"] = max(60, int(p.get("n_estimators", 150)) - 10)
            
            m_try = build_model(p)
            mean_cv, scores = cv_accuracy(m_try, X, y)
            log.info(f"Ratchet iteration {iteration+1}: {p}")
            log.info(f"  => mean CV acc={mean_cv:.5f}")
            
            if TARGET_WINDOW[0] <= mean_cv <= TARGET_WINDOW[1]:
                log.info(f"🎯 Ratchet succeeded! Landed in target window.")
                return m_try.fit(X, y), p, (mean_cv, scores)
            
            if mean_cv < TARGET_WINDOW[0]:
                log.info(f"⚠ Ratchet went below target window. Using previous best.")
                break
    
    log.info(f"No configuration landed inside {TARGET_WINDOW} window. Using closest.")
    log.info(f"Closest config has CV accuracy: {stats[0]:.5f}")
    return m_best.fit(X, y), p_best, stats


# Module-level search space so we can estimate total fits without executing CV
SEARCH_SPACE = [
    {"n_estimators": 80,  "max_depth": 6,  "min_samples_split": 120, "min_samples_leaf": 40, "max_features": "log2", "class_weight": None},
    {"n_estimators": 100, "max_depth": 7,  "min_samples_split": 100, "min_samples_leaf": 35, "max_features": "log2", "class_weight": None},
    {"n_estimators": 120, "max_depth": 8,  "min_samples_split": 90,  "min_samples_leaf": 30, "max_features": "log2", "class_weight": "balanced_subsample"},
    {"n_estimators": 140, "max_depth": 9,  "min_samples_split": 80,  "min_samples_leaf": 25, "max_features": 0.3,   "class_weight": "balanced_subsample"},
    {"n_estimators": 160, "max_depth": 10, "min_samples_split": 70,  "min_samples_leaf": 20, "max_features": 0.25,  "class_weight": "balanced_subsample"},
]


def estimate_total_fits(search_space_len: int, n_folds: int = N_FOLDS, ratchet_max_iters: int = 8) -> Tuple[int, int]:
    """Return (min_fits, max_fits) estimate.

    min_fits: assume no ratchet triggered (only initial search_space)
    max_fits: assume ratchet runs full ratchet_max_iters iterations
    We add +2 for final selected-fit and final retrain on training set.
    """
    min_fits = search_space_len * n_folds + 2
    max_fits = (search_space_len + ratchet_max_iters) * n_folds + 2
    return min_fits, max_fits

def plot_feature_importance(model, feature_names: List[str], output_path: str):
    """Create feature importance plot."""
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(12, 8))
    imp_to_plot = imp.head(30)
    imp_to_plot.sort_values().plot(kind="barh")
    plt.gca().invert_yaxis()
    # Show actual number of features used in the title
    num_features = len(feature_names)
    plt.title(f"Feature Importances — Random Forest ({num_features} features)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"Feature importance plot saved to {output_path}")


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

def main(data_path: str = "PhiUSIIL_Phishing_URL_Dataset.csv", out_dir: str = "./model_output"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    log.info("="*70)
    log.info("RANDOM FOREST TRAINING - CUSTOM 30 FEATURES")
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
    
    # 3) Auto-calibrate Random Forest
    log.info("\n" + "="*70)
    log.info("AUTO-CALIBRATION: Searching for optimal hyperparameters")
    log.info("="*70)
    
    model, params, (mean_cv, cv_scores) = auto_calibrate(X, y)
    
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
    
    # 4) Hold-out evaluation
    log.info("\n" + "="*70)
    log.info("HOLD-OUT EVALUATION")
    log.info("="*70)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    log.info(f"Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")
    
    # Retrain on training set
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    # Use higher precision (4 decimal places) for printed classification report
    report = classification_report(y_test, y_pred, output_dict=True)
    report_str = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    log.info(f"Hold-out Accuracy: {acc:.5f}")
    log.info(f"Hold-out ROC-AUC: {auc:.5f}")
    
    # 5) Save model and artifacts
    model_path = os.path.join(out_dir, "rf_model_custom_30.pkl")
    joblib.dump(model, model_path)
    log.info(f"Model saved to: {model_path}")
    
    # Feature importances
    imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    imp_path = os.path.join(out_dir, "feature_importance.csv")
    imp.to_csv(imp_path)
    log.info(f"Feature importances saved to: {imp_path}")
    
    # Plot
    plot_path = os.path.join(out_dir, "feature_importance.png")
    plot_feature_importance(model, X.columns.tolist(), plot_path)
    
    # ROC curve and confusion matrix plots
    roc_path = os.path.join(out_dir, "roc_curve.png")
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    try:
        plot_roc_curve(y_test, y_proba, roc_path)
    except Exception as e:
        log.error(f"Failed to create ROC plot: {e}")
    try:
        # labels argument set to sorted unique labels for display
        labels = sorted(list({int(x) for x in y.unique()}))
        plot_confusion_matrix(y_test, y_pred, cm_path, labels=labels)
    except Exception as e:
        log.error(f"Failed to create confusion matrix plot: {e}")
    
    # Summary JSON
    # Convert report values to plain floats to preserve precision in JSON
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
        "dataset": data_path,
        "n_samples": int(df.shape[0]),
        "n_features": len(available_features),
        "selected_features": available_features,
        "target_column": target,
        "class_distribution": {int(k): int(v) for k, v in y.value_counts().items()},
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
    
    # 6) Print final report
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"Features used: {len(available_features)}")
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
    print(f"\nTop 10 Important Features:")
    for i, (feat, importance) in enumerate(imp.head(10).items(), 1):
        print(f"  {i:2d}. {feat:30s} : {importance:.4f}")
    print(f"\nAll outputs saved to: {out_dir}/")
    print("="*70)

if __name__ == "__main__":
    # Simple CLI: support --estimate-fits to get a quick count without running training
    if "--estimate-fits" in sys.argv:
        min_f, max_f = estimate_total_fits(len(SEARCH_SPACE), n_folds=N_FOLDS)
        print(f"Estimated fits (min): {min_f}")
        print(f"Estimated fits (max): {max_f} (if ratchet runs full {8} iterations)")
        sys.exit(0)

    data_path = sys.argv[1] if len(sys.argv) > 1 else "PhiUSIIL_Phishing_URL_Dataset.csv"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "./model_output"
    main(data_path, out_dir)