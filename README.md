# ReviewLens

**An explainable and uncertainty-aware sentiment analysis platform for customer reviews.**

ReviewLens is an academic project focused on binary sentiment classification of customer reviews. It combines machine learning, probability calibration, robustness evaluation, and a REST API to study both predictive performance and model limitations.

> **Project status:** Research and backend development in progress. The frontend and some planned features are not yet complete.

## 1. Project Overview

ReviewLens aims to build a reproducible sentiment analysis system that classifies customer reviews as:

- **Positive** (label `1`)
- **Negative** (label `0`)

Beyond classification accuracy, the project investigates:

- The comparison of classical machine learning models.
- Probability calibration for uncertainty estimation.
- Model behavior on difficult linguistic cases.
- Feature-level explanations based on TF-IDF and linear model coefficients.
- Reliable access to predictions through a REST API.

The system currently focuses on English-language Yelp reviews. It is not presented as a multilingual sentiment analysis system.

## 2. Main Objectives

1. Develop a reproducible binary sentiment classification pipeline.
2. Compare Logistic Regression, Linear Support Vector Machine, and Multinomial Naive Bayes.
3. Evaluate the selected model on an untouched official test set.
4. Investigate sigmoid probability calibration.
5. Assess robustness to negation, sarcasm, mixed sentiment, ambiguity, short reviews, and complex sentences.
6. Provide a maintainable backend API.
7. Document limitations and support future improvements.

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model persistence | Joblib |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, HTTPX |
| Code quality | Ruff |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Matplotlib |

## 4. Dataset

ReviewLens uses the Yelp Polarity dataset:

- Source: Hugging Face, `fancyzhx/yelp_polarity`
- Training split: 560,000 reviews
- Official test split: 38,000 reviews
- Classes: 280,000 negative and 280,000 positive training examples
- Input column: `text`
- Target column: `label`

The raw dataset is not included in this repository. It can be downloaded using:

```powershell
python download_dataset.py
```

The raw dataset directory is excluded through `.gitignore`.

## 5. Model Evaluation

### 5.1 Model comparison

The models were compared using a stratified 80/20 split of the training dataset and a shared TF-IDF representation.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Linear SVM | 0.9542 | 0.9544 | 0.9540 | 0.9542 |
| Logistic Regression | 0.9513 | 0.9522 | 0.9503 | 0.9512 |
| Multinomial Naive Bayes | 0.9134 | 0.9085 | 0.9194 | 0.9139 |

Logistic Regression results come from the separate baseline experiment. Its training time was not measured in the comparison script.

### 5.2 Final official test evaluation

The selected TF-IDF + Linear SVM pipeline was trained on all 560,000 training examples and evaluated on the untouched 38,000-example official test split.

| Metric | Result |
|---|---:|
| Accuracy | 0.9574 |
| Precision | 0.9571 |
| Recall | 0.9577 |
| F1-score | 0.9574 |

Confusion matrix:

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 18,184 | 816 |
| Actual Positive | 803 | 18,197 |

These results describe performance on this dataset and should not be interpreted as a guarantee of performance on other domains.

## 6. Probability Calibration

The Linear SVM decision score is not itself a probability. ReviewLens therefore includes a separate sigmoid-calibrated model.

The calibration experiment uses a split of the original training data:

| Subset | Samples | Purpose |
|---|---:|---|
| Training | 448,000 | Fit TF-IDF and Linear SVM |
| Calibration | 56,000 | Fit sigmoid calibration |
| Evaluation | 56,000 | Evaluate calibrated probabilities |

Reported calibration evaluation:

| Metric | Result |
|---|---:|
| Accuracy | 0.9554 |
| F1-score | 0.9554 |
| Brier score | 0.0340 |
| Log loss | 0.1199 |
| Expected Calibration Error (10 bins) | 0.0028 |

Calibration is evaluated separately from the official test experiment. A low calibration error on this split does not guarantee reliable confidence estimates for ambiguous or out-of-domain reviews.

## 7. Robustness Evaluation

A handcrafted diagnostic benchmark (V2) contains 60 cases across six categories:

- Ambiguous
- Complex
- Mixed sentiment
- Negation
- Sarcasm
- Short reviews

Of these cases, 42 have binary reference labels and 18 are intentionally left unlabeled because their sentiment is ambiguous.

Results on the 42 labeled cases:

| Metric | Result |
|---|---:|
| Accuracy | 0.8095 |
| Precision | 0.6316 |
| Recall | 0.9231 |
| F1-score | 0.7500 |

The benchmark highlights weaknesses, particularly with sarcasm. It is small, manually annotated, and diagnostic; it is not a representative estimate of real-world generalization.

See:

- `reports/ROBUSTNESS_V2_ANALYSIS.md`
- `reports/ROBUSTNESS_ERROR_EXPLANATION.md`
- `dataset/robustness/ANNOTATION_GUIDELINES.md`

## 8. Project Structure

```text
ReviewLens/
├── backend/              # FastAPI application and services
├── ml/                   # Prediction and model loading
├── tests/                # Automated tests
├── frontend/             # Web interface (in progress)
├── dataset/
│   └── robustness/       # Handcrafted robustness benchmark
├── models/               # Trained model artifacts
├── reports/              # Metrics, figures and analysis
├── docs/                 # Technical and scientific documentation
├── download_dataset.py   # Dataset download script
├── train_baseline.py     # Logistic Regression baseline
├── compare_models.py     # Model comparison
├── evaluate_final.py     # Official test evaluation
├── calibrate_model.py    # Sigmoid calibration experiment
├── evaluate_calibration.py
├── robustness_test.py
├── requirements.txt
├── requirements-dev.txt
└── requirements-research.txt
```

Raw datasets, virtual environments, local backups, and local environment snapshots are excluded from version control.

## 9. Installation

### Requirements

- Python 3.13 (the current development environment)
- Git
- A virtual environment

### Windows PowerShell

```powershell
git clone <REPOSITORY_URL>
cd ReviewLens

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -r requirements-research.txt

python download_dataset.py
```

The research requirements are needed for dataset download, visualization, and research scripts. The development requirements include the API, testing, and code-quality dependencies.


## 10. Running the API

From the repository root:

```powershell
uvicorn backend.app.main:app --reload
```

Available endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Liveness check |
| GET | `/ready` | Model availability check |
| POST | `/predict` | Standard sentiment prediction |
| POST | `/predict/calibrated` | Sentiment prediction with calibrated probabilities |

Interactive API documentation:

`http://127.0.0.1:8000/docs`

The calibrated endpoint returns negative and positive class probabilities, as well as the probability assigned to the predicted class.

These probabilities are produced by a separately trained and calibrated model. They should not be confused with the decision scores of the standard Linear SVM.


## 11. Running Tests

Run the complete test suite:

```powershell
python -m pytest -v
```

Latest verified result (16 December 2026):

- 28 tests passed
- 0 failed
- 1 dependency deprecation warning

The warning originates from an OpenTelemetry dependency used by FastAPI.

## 12. Documentation

Project documentation is maintained in `docs/` and `reports/`.

Planned documentation includes:

- System architecture
- Scientific methodology
- Experiment descriptions
- API reference
- Installation and contribution guides
- Project progress and decisions

## 13. Current Limitations

- The current task is binary sentiment classification.
- The main dataset is Yelp Polarity and is predominantly English.
- Sarcasm remains a significant weakness in the diagnostic benchmark.
- Ambiguous reviews are not yet handled through a validated abstention mechanism.
- Calibration on in-domain data does not guarantee reliable confidence on out-of-domain inputs.
- Feature contributions describe model associations, not causal explanations.
- The frontend and history functionality are still under development.

## 14. Academic Project

ReviewLens is being developed as a final-year academic project (PFE).

The repository is intended to support collaboration between project members, supervisor review, experiment reproducibility, and preparation of the final academic report.

All reported results should remain traceable to their scripts, configurations, datasets, and evaluation protocols.
