# ===============================================================
# PROPER RANDOM FOREST TRAINING ON PHIUSIIL PHISHING URL DATASET
# TUNED FOR REALISTIC 98-99% ACCURACY (WITH CV & REGULARIZATION)
# ===============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import joblib
import os
import logging

# Set up logging for production
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    try:
        # ---------------------------------------------------------------
        # 1️⃣ Load the dataset
        # ---------------------------------------------------------------
        DATA_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"  # Update to your full path

        # Attempt to read the CSV with multiple encoding fallbacks to handle
        # files that may include a BOM or use a different encoding (e.g. UTF-16,
        # latin1, cp1252). This prevents the common UnicodeDecodeError seen
        # when pandas tries to read a non-UTF-8 file.
        df = None
        encodings_to_try = [None, 'utf-8-sig', 'utf-16', 'latin1', 'cp1252']
        for enc in encodings_to_try:
            try:
                if enc is None:
                    df = pd.read_csv(DATA_PATH)
                else:
                    df = pd.read_csv(DATA_PATH, encoding=enc)
                logger.info(f"✅ Dataset loaded with encoding={enc or 'default'}: {df.shape}")
                logger.info(f"Sample columns: {df.columns.tolist()[:10]} ...")
                break
            except UnicodeDecodeError as ude:
                logger.warning(f"Failed to read file with encoding={enc}: {ude}")
            except Exception as e:
                # If it's not a decoding issue, re-raise so we don't silently hide
                # problems such as corrupt files or incorrect separators.
                logger.error(f"Error reading CSV with encoding={enc}: {e}")
                raise

        if df is None:
            raise RuntimeError(
                "Unable to read the dataset file with tried encodings. "
                "Please verify the file is a CSV and try opening it in an editor to check encoding."
            )

        # Auto-detect label
        target_candidates = [c for c in df.columns if 'label' in c.lower() or 'phish' in c.lower() or 'class' in c.lower()]
        TARGET_COL = target_candidates[0] if target_candidates else "label"
        logger.info(f"Using target: {TARGET_COL}")

        # ---------------------------------------------------------------
        # 2️⃣ Select top 25 features (based on prior analysis)
        # ---------------------------------------------------------------
        top_25_features = [
            "URLSimilarityIndex", "LineOfCode", "NoOfExternalRef", "NoOfImage", "NoOfSelfRef",
            "NoOfJS", "HasCopyrightInfo", "NoOfCSS", "HasSocialNet", "LargestLineLength",
            "URLCharProb", "LetterRatioInURL", "DegitRatioInURL", "NoOfOtherSpecialCharsInURL",
            "URLLength", "CharContinuationRate", "DomainTitleMatchScore", "IsHTTPS",
            "HasDescription", "NoOfDegitsInURL", "IsResponsive", "NoOfiFrame",
            "DomainLength", "Pay", "NoOfLettersInURL"
        ]

        # Filter to existing features
        top_25_features = [f for f in top_25_features if f in df.columns]
        logger.info(f"✅ Using {len(top_25_features)} features: {top_25_features}")

        # ---------------------------------------------------------------
        # 3️⃣ Prepare data
        # ---------------------------------------------------------------
        X = df[top_25_features].fillna(0)
        y = df[TARGET_COL].astype(int)

        logger.info(f"Class distribution: {y.value_counts(normalize=True).to_dict()}")

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # ---------------------------------------------------------------
        # 4️⃣ Hyperparameter Tuning with GridSearchCV (for optimal 98-99%)
        # ---------------------------------------------------------------
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 15],
            'min_samples_split': [50, 100]
        }

        rf_base = RandomForestClassifier(
            random_state=42, n_jobs=-1, class_weight="balanced_subsample"
        )

        grid_search = GridSearchCV(
            rf_base, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)

        rf = grid_search.best_estimator_
        logger.info(f"Best params: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")

        # ---------------------------------------------------------------
        # 5️⃣ Full Cross-Validation for Robust Evaluation
        # ---------------------------------------------------------------
        cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
        logger.info("\n=== 🧠 5-Fold Cross-Validation ===")
        logger.info(f"Mean CV Accuracy: {cv_scores.mean():.4f}")
        logger.info(f"CV Std: {cv_scores.std():.4f}")
        logger.info(f"CV Scores: {cv_scores}")

        # ---------------------------------------------------------------
        # 6️⃣ Test Set Evaluation
        # ---------------------------------------------------------------
        y_pred = rf.predict(X_test)
        y_proba = rf.predict_proba(X_test)[:, 1]

        logger.info("\n=== 🧠 Test Set Performance ===")
        logger.info(classification_report(y_test, y_pred))
        logger.info(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"\nConfusion Matrix:\n{cm}")

        # ---------------------------------------------------------------
        # 7️⃣ Feature Importance Visualization & Save
        # ---------------------------------------------------------------
        feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

        plt.figure(figsize=(10, 8))
        feat_imp.plot(kind="barh", color="skyblue")
        plt.gca().invert_yaxis()
        plt.title("Top 25 Feature Importances - Tuned Random Forest")
        plt.xlabel("Importance Score")
        plt.tight_layout()
        # Ensure output directory exists before attempting to save plots
        os.makedirs("./model_output", exist_ok=True)
        plt.savefig("./model_output/importance_plot.png", dpi=300, bbox_inches='tight')
        plt.close()

        # ---------------------------------------------------------------
        # 8️⃣ Save Model, Metrics & Artifacts
        # ---------------------------------------------------------------
        os.makedirs("./model_output", exist_ok=True)
        joblib.dump(rf, "./model_output/random_forest_phiusiil_proper.pkl")
        feat_imp.to_csv("./model_output/feature_importance_proper.csv")
        pd.DataFrame({'cv_scores': cv_scores}).to_csv("./model_output/cv_scores.csv")
        pd.DataFrame(grid_search.cv_results_).to_csv("./model_output/grid_search_results.csv")

        logger.info("\n✅ Proper model trained & saved in ./model_output/")

    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        raise

if __name__ == "__main__":
    main()