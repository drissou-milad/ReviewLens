# ReviewLens — Project Status

**Last updated:** 16 December 2026
**Project type:** Final-year academic project (PFE)
**Status:** Research and backend development in progress

## 1. Project Summary

ReviewLens is a binary sentiment analysis platform for customer reviews. The project investigates classical machine learning, probability calibration, robustness, feature-level explanations, and API integration.

The repository is the shared source of truth for project code, experiments, results, documentation, and collaboration.

## 2. Completed Work

### Dataset and exploration
- [x] Yelp Polarity dataset downloaded and inspected.
- [x] Training and official test splits audited.
- [x] Class distribution and review lengths analyzed.
- [x] Exploratory figures generated.
- [x] Raw dataset excluded from Git.

### Machine learning
- [x] TF-IDF feature extraction implemented.
- [x] Logistic Regression baseline trained.
- [x] Linear SVM and Multinomial Naive Bayes compared.
- [x] Final Linear SVM trained on the complete training split.
- [x] Official test evaluation performed.
- [x] Error analysis performed.
- [x] Model artifacts saved.

### Probability calibration
- [x] Sigmoid calibration implemented.
- [x] Independent calibration evaluation performed.
- [x] Brier score, log loss, and ECE calculated.
- [x] Calibration curve generated.

### Robustness
- [x] Handcrafted robustness benchmark V2 created.
- [x] Annotation guidelines documented.
- [x] Six categories evaluated.
- [x] Error explanations generated.
- [x] Limitations documented.

### Backend
- [x] FastAPI application implemented.
- [x] Prediction service implemented.
- [x] Request and response schemas implemented.
- [x] Standard and calibrated prediction endpoints implemented.
- [x] Liveness (`/health`) and readiness (`/ready`) checks implemented.
- [x] Model availability checks implemented.
- [x] Automated API and predictor tests created.
- [x] Latest verified test run: 28 passed, 0 failed, 1 dependency deprecation warning.
- [x] Ruff linting and formatting checks passed.

### Repository preparation
- [x] `.gitignore` created.
- [x] Requirements separated into main, development, and research files.
- [x] README created.
- [ ] Final documentation review.
- [ ] Git repository initialization.
- [ ] First commit and private GitHub publication.
- [ ] Collaborator access configuration.

## 3. Recorded Experimental Results

### Model comparison

| Model | Accuracy | F1-score |
|---|---:|---:|
| Linear SVM | 0.9542 | 0.9542 |
| Logistic Regression | 0.9513 | 0.9512 |
| Multinomial Naive Bayes | 0.9134 | 0.9139 |

These comparison results use a stratified validation split from the training dataset.

### Final official test evaluation

Selected model: TF-IDF + Linear SVM

| Metric | Result |
|---|---:|
| Accuracy | 0.9574 |
| Precision | 0.9571 |
| Recall | 0.9577 |
| F1-score | 0.9574 |

Training samples: 560,000
Official test samples: 38,000

### Calibration evaluation

| Metric | Result |
|---|---:|
| Accuracy | 0.9554 |
| F1-score | 0.9554 |
| Brier score | 0.0340 |
| Log loss | 0.1199 |
| ECE (10 bins) | 0.0028 |

The calibration experiment uses separate training, calibration, and evaluation subsets from the original training data. These results must not be confused with the official test evaluation.

### Robustness benchmark V2

| Metric | Result |
|---|---:|
| Total cases | 60 |
| Labeled cases | 42 |
| Unlabeled ambiguous cases | 18 |
| Accuracy on labeled cases | 0.8095 |
| Precision | 0.6316 |
| Recall | 0.9231 |
| F1-score | 0.7500 |

The benchmark is handcrafted and diagnostic. Sarcasm remains a significant weakness.

## 4. Current Technical Architecture

- `backend/`: REST API, routes, schemas, services, configuration.
- `ml/`: model loading and prediction logic.
- `models/`: serialized baseline, final, and calibrated models.
- `dataset/`: dataset instructions and robustness benchmark.
- `reports/`: metrics, figures, and scientific analysis.
- `tests/`: automated tests.
- `frontend/`: web interface under development.

## 5. Current Limitations

- Binary sentiment classification only.
- Main dataset is predominantly English.
- Sarcasm and contextual interpretation remain challenging.
- Ambiguous inputs do not yet have a validated abstention mechanism.
- Calibration does not guarantee reliable confidence on out-of-domain data.
- Feature contributions are model associations, not causal explanations.
- Frontend history functionality is incomplete.
- Robustness benchmark is small and manually annotated.

## 6. Next Priorities

### Priority 1 — Repository and collaboration
- [ ] Complete documentation.
- [ ] Review files before publication.
- [ ] Initialize Git.
- [ ] Publish a private GitHub repository.
- [ ] Add the project partner with write access.
- [ ] Configure supervisor access.
- [ ] Define branch and pull request workflow.

### Priority 2 — Backend and ML quality
- [ ] Review API error handling and validation.
- [ ] Review model artifact loading and version compatibility.
- [ ] Expand automated tests.
- [ ] Improve robustness analysis.
- [ ] Define a reliable uncertainty/abstention strategy.

### Priority 3 — Application
- [ ] Complete frontend integration.
- [ ] Implement prediction history.
- [ ] Connect the frontend to the API.
- [ ] Test the complete application.

### Priority 4 — Academic report
- [ ] Document the scientific methodology.
- [ ] Document architecture and design decisions.
- [ ] Prepare reproducible experiment tables and figures.
- [ ] Discuss limitations and threats to validity.
- [ ] Prepare the final PFE mémoire.

## 7. Collaboration Rules

- Use Git branches for independent work.
- Avoid pushing directly to the main branch for substantial changes.
- Submit pull requests for review.
- Do not commit raw datasets, virtual environments, secrets, or local backups.
- Record significant scientific or architectural decisions.
- Keep experiment scripts and reports synchronized.
- Do not modify the official test set for model tuning.

## 8. Progress Update Rules

Update this file whenever:
- A milestone is completed.
- An experiment is added or repeated.
- A metric changes.
- A limitation is discovered or resolved.
- A major technical decision is made.
- A task is assigned or blocked.

This file records the project state; it does not replace detailed experiment reports or the academic mémoire.
