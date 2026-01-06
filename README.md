# Phishing URL Detection — PhiUSIIL Dataset

This repository contains code and outputs for training and evaluating machine learning models to detect phishing URLs using the PhiUSIIL dataset.

**Overview**
- **Project:** Binary classification to detect phishing URLs.
- **Dataset:** `PhiUSIIL_Phishing_URL_Dataset.csv`
- **Languages / tools:** Python, scikit-learn, pandas, numpy.

**Files & scripts**
- `check_env.py`: Environment checks and prerequisites helper.
- `train_rf_phiusiil_97_99.py`: Train Random Forest models and save outputs.
- `train_rf_phiusiil_97_99_UPDATED.py`: Updated Random Forest training script (improvements/variants).
- `new_feature_testing.py`: Run feature tests / inference against trained model(s).
- `new_feature_testingSVM.py`: Testing / inference pipeline for SVM models.
- `Untitled-1.py`: Scratch / experiments.

**Model outputs**
- `model_output/`: Random Forest model artifacts and summaries (e.g., `cv_scores.csv`, `feature_importance.csv`, `training_summary.json`).
- `svm_output/`: SVM outputs and calibration checkpoints.

**Quickstart / Requirements**
1. Create and activate a virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install common packages used by this project (adjust versions as needed):

```bash
pip install pandas numpy scikit-learn joblib matplotlib seaborn
```

Python 3.8+ is recommended.

**Usage examples**
- Train Random Forest (default behavior implemented in script):

```bash
python train_rf_phiusiil_97_99.py
```

- Or run the updated RF training script:

```bash
python train_rf_phiusiil_97_99_UPDATED.py
```

- Run a feature test or inference using a trained model:

```bash
python new_feature_testing.py
```

- Run SVM tests:

```bash
python new_feature_testingSVM.py
```

**Reproducing / Inspecting results**
- Check `model_output/` for trained model artifacts, cross-validation scores, and feature importance CSVs.
- Check `svm_output/` for SVM checkpoints and training summaries.

**Notes & suggestions**
- If you need a `requirements.txt`, generate it with `pip freeze > requirements.txt` after installing packages in your venv.
- Consider adding a small example notebook or a `scripts/` wrapper to simplify common tasks.

**License**
- Choose a license (e.g., MIT) and add a `LICENSE` file if you plan to publicize the repo.

**Authors**
- Muhammad Abuzar (m.abuzar00000@gmail.com)
- Muhammad Emad Amjad (emad.amjad@numl.edu.pk)

**Contact / Next steps**
- Open an issue or PR with improvements, add automated tests, and include a `requirements.txt` for reproducibility.
