# Customer Review Sentiment Analysis

A Streamlit application that classifies customer reviews into **Negative**, **Neutral**, or **Positive** sentiment.

## Features

- Analyze a single review, with an optional review title.
- Analyze batches from CSV, XLSX, or XLS files.
- Accept a `body` column with an optional `title` column, or a pre-combined `text` column.
- View predictions and download the completed results as CSV.

## Run locally

Python 3.12 is recommended for the saved model artifact.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Deploy publicly with Streamlit Community Cloud

1. Push this folder to a **public GitHub repository**.
2. Open <https://share.streamlit.io/> and sign in with GitHub.
3. Choose **Deploy an app** and select the repository.
4. Set the branch to `main` and the main file path to `app.py`.
5. In **Advanced settings**, select Python `3.12`, then deploy.

Streamlit will provide a public `*.streamlit.app` URL after deployment succeeds. The app updates when changes are pushed to the connected GitHub branch.

## Deployment notes

- `sentiment_model.pkl` is deliberately in the same folder as `app.py`, which is where the app loads it from.
- The artifact contains the trained Linear SVM, TF-IDF vectorizer, label mapping, and selected model name. The scikit-learn dependency is pinned to the artifact's recorded version (`1.9.1`) to reduce model-serialization compatibility issues.
- The original training notebook, training spreadsheet, prediction export, and presentation are not needed at runtime and are not included in this deploy bundle.
- Do not replace `sentiment_model.pkl` with a model file from an untrusted source; Joblib model files use Python serialization.
