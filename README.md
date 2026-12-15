<h1 align="center">ReviewPulse</h1>

<p align="center">
  <strong>Customer Review Sentiment Analysis</strong><br />
  An NLP application for classifying customer feedback into Positive, Neutral, and Negative sentiment.
</p>

<p align="center">
  <code>Python</code> &nbsp; <code>Streamlit</code> &nbsp; <code>TF-IDF</code> &nbsp; <code>Linear SVM</code>
</p>

---

## Overview

ReviewPulse turns written customer feedback into structured sentiment labels. It provides two analysis workflows: classify an individual review or process a collection of reviews from a CSV or Excel file.

The application uses a trained **Linear Support Vector Machine (Linear SVM)** classifier with a fitted **TF-IDF** vectorizer. Both are stored in `sentiment_model.pkl`, allowing the application to perform inference without retraining the model at startup.

## Interface

The interface is organised around two workflows, with a focused review-entry form, an at-a-glance prediction result, and a batch-analysis view for reviewing sentiment distribution and exporting results.

<p align="center">
  <img src="screenshots/01-single-review.png" alt="ReviewPulse single-review analysis interface" width="100%" />
  <br />
  <em>Single-review workspace</em>
</p>

<p align="center">
  <img src="screenshots/02-single-prediction.png" alt="ReviewPulse example positive sentiment prediction" width="100%" />
  <br />
  <em>Individual prediction result</em>
</p>

<p align="center">
  <img src="screenshots/03-batch-analysis.png" alt="ReviewPulse batch sentiment analysis interface and result summary" width="100%" />
  <br />
  <em>Batch analysis and sentiment distribution</em>
</p>

> **Preview note:** The images above are static interface previews of the redesigned layout. The single-review example and batch table use sample review text; the batch counts are illustrative outputs from the saved model, not results from the original training dataset.

## Key capabilities

- **Individual review classification** — enter a review with an optional title and receive one sentiment label.
- **Batch classification** — process CSV, XLSX, and XLS files.
- **Flexible input structure** — use a `body` column with an optional `title` column, or a single `text` column.
- **Three sentiment classes** — Positive, Neutral, and Negative.
- **Batch summary** — review the predicted class distribution and inspect a results table.
- **CSV export** — download the complete processed dataset with the predicted sentiment column.
- **Cached model loading** — load the serialized model once per application process.

## How it works

```mermaid
flowchart TD
    A[Review text or CSV / Excel file] --> B[Prepare review text]
    B --> C[TF-IDF vectorization]
    C --> D[Trained Linear SVM]
    D --> E[Positive / Neutral / Negative]
    E --> F[Display prediction]
    E --> G[Batch summary and CSV export]
```

For individual analysis, the optional review title is combined with the review body before vectorization. For batch analysis, the application uses `body` and optional `title` columns when available, or reads the complete review from `text`. Empty review entries are left unclassified.

## Machine learning approach

### Data preparation

The training workflow reads the project review dataset and prepares the text and sentiment labels. The documented preparation steps are:

1. Remove records without a rating or review body.
2. Retain valid star ratings from 1 to 5.
3. Remove duplicate records based on title, body, and rating.
4. Trim whitespace and combine the title and body into a review text field.
5. Map star ratings to sentiment classes:

| Star rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

The data is split into **70% training, 15% validation, and 15% testing** subsets using stratified splits.

### Text features and classifier selection

The fitted TF-IDF vectorizer uses unigram and bigram features, a maximum vocabulary size of 20,000 features, a minimum document frequency of 2, and sublinear term-frequency scaling.

The training workflow compares five classifiers:

- Logistic Regression
- Random Forest
- Linear SVM
- Multinomial Naive Bayes
- LightGBM

**Linear SVM** is the selected classifier for the application. The selection is based on validation Macro F1. The test set is retained for final evaluation rather than model selection.

> **Label interpretation:** The sentiment labels are derived from star ratings. They should be understood as rating-based sentiment labels, not as independent human annotations of the review text.

## Technology stack

| Area | Tools |
|---|---|
| Application | Streamlit |
| Language | Python |
| Data handling | Pandas, NumPy |
| Text representation | TF-IDF |
| Classification | scikit-learn, Linear SVM |
| Model serialization | Joblib |
| Excel file support | openpyxl, xlrd |

## Repository structure

```text
ReviewPulse/
├── app.py
├── sentiment_model.pkl
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── screenshots/
    ├── 01-single-review.png
    ├── 02-single-prediction.png
    └── 03-batch-analysis.png
```

## Run locally

### Requirements

- Python installed on your machine.
- The project files, including `sentiment_model.pkl`.

### 1. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Start the application

```bash
streamlit run app.py
```

## Input file format

A batch file must contain one of the following structures. Column names are matched without regard to capitalisation or surrounding whitespace.

**Option A — separate review title and body**

| title | body |
|---|---|
| Battery life | The battery lasts all day and works as expected. |
| Delivery | The package arrived late and the box was damaged. |

The `title` column is optional when `body` is present.

**Option B — combined review text**

| text |
|---|
| Battery life. The battery lasts all day and works as expected. |
| Delivery. The package arrived late and the box was damaged. |

### Output fields

The batch result retains the uploaded columns and adds:

- `Predicted_Sentiment` — the predicted sentiment class.
- `Confidence` — blank for this Linear SVM implementation because the estimator does not expose `predict_proba` in the saved artifact.

The on-screen table displays up to the first 500 rows. The CSV export contains the complete processed table.

## Model and data considerations

- The saved model was serialized with Joblib. Only use model artifacts from a trusted source.
- Keep the scikit-learn version aligned with the environment used to create the artifact. The provided dependency file pins the version used for serialization.
- Do not commit credentials, access tokens, private datasets, or local environment files.
- A sentiment prediction is a model output, not a verified fact about a product, seller, or customer experience. Interpret results in context.

---

<p align="center"><sub>ReviewPulse · Customer Review Sentiment Analysis</sub></p>
