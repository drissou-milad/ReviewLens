# Contributing to ReviewLens

Thank you for contributing to ReviewLens.

This guide explains how to set up the development environment, run the project, execute tests, and collaborate safely using Git and GitHub.

## 1. Development environment

The primary development environment is:

- Windows 10/11
- PowerShell
- Python 3.13
- Git

Other operating systems may work, but the commands below are written for Windows PowerShell.

## 2. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/ReviewLens.git
cd ReviewLens
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

## 3. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Install dependencies

For backend development and testing:

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

For dataset downloads and research experiments:

```powershell
pip install -r requirements-research.txt
```

Do not upload your virtual environment to GitHub.

## 5. Dataset setup

The raw Yelp Polarity dataset is not included in the repository.

Download it locally using:

```powershell
python download_dataset.py
```

Raw dataset files are excluded from Git through `.gitignore`.

## 6. Run the API

From the project root:

```powershell
uvicorn backend.app.main:app --reload
```

The API is available at:

- `http://127.0.0.1:8000`
- Swagger documentation: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health`
- Readiness endpoint: `http://127.0.0.1:8000/ready`
- Calibrated prediction: `POST http://127.0.0.1:8000/predict/calibrated`

Stop the server with `Ctrl + C`.

## 7. Run tests

Run the complete test suite:

```powershell
python -m pytest -v
```

Run a specific test file:

```powershell
python -m pytest tests/test_api.py -v
python -m pytest tests/test_predictor.py -v
```

All tests should pass before submitting changes.

## 8. Git collaboration workflow

Do not work directly on the `main` branch.

Create a branch for each task:

```powershell
git switch main
git pull origin main
git switch -c feature/short-description
```

Examples:

- `feature/prediction-history`
- `fix/api-validation`
- `docs/methodology`
- `test/robustness-cases`

After making changes:

```powershell
git status
git add .
git commit -m "Add a clear description of the change"
git push -u origin feature/short-description
```

Then open a Pull Request on GitHub and request a review.

Do not merge your own changes into `main` without agreement from the project owner.

## 9. Experiment documentation

Every significant ML experiment should be reproducible and documented.

Record at least:

- Experiment objective
- Dataset and split used
- Model and hyperparameters
- Evaluation metrics
- Results
- Limitations and observations
- Date and relevant script names

Do not modify the official test set for model tuning.

The robustness benchmark is diagnostic. Do not use it for training or hyperparameter optimization unless the methodology is explicitly revised and documented.

## 10. Important project rules

- Never commit passwords, API keys, tokens, or `.env` files.
- Do not commit `.venv/`, raw datasets, temporary files, or local databases.
- Do not overwrite trained model artifacts without documenting the experiment.
- Do not report calibrated probabilities as if they came from the uncalibrated Linear SVM.
- Do not describe feature contributions as causal explanations.
- Do not claim multilingual support based on occasional non-English dataset examples.
- Preserve existing evaluation reports unless a replacement is documented.
- Discuss major architectural or methodological changes before implementing them.

## 11. Communication

Before starting a significant task, agree on its scope and expected deliverable.

Keep Pull Requests focused and explain:

1. What changed?
2. Why was it changed?
3. How was it tested?
4. Are there limitations or known issues?

The goal is to maintain a reproducible, understandable, and academically defensible project.
