# Customer Review Sentiment Analysis

An interactive natural language processing application that classifies customer reviews as **Negative**, **Neutral**, or **Positive**. The application supports single-review predictions and batch analysis of CSV and Excel files through a Streamlit interface.

## Overview

Customer feedback often arrives as large collections of written reviews. This project provides a simple workflow for turning that text into sentiment labels that can be inspected individually or exported for further analysis.

The deployed application uses a trained **Linear Support Vector Machine (Linear SVM)** model with **TF-IDF** text features. The classifier and its fitted vectorizer are packaged together in `sentiment_model.pkl`, so the application can run inference without retraining the model at startup.

## Features

- **Product-style interface** — branded workspace, responsive layout, and clearly separated analysis workflows.
- **Single-review analysis** — enter a review and optionally include its title.
- **Batch analysis** — upload `.csv`, `.xlsx`, or `.xls` files.
- **Flexible input schema** — provide a `body` column with an optional `title` column, or provide a pre-combined `text` column.
- **Three sentiment classes** — Negative, Neutral, and Positive.
- **Results preview** — inspect a formatted batch summary and the first 500 prediction rows in the app.
- **CSV export** — download the complete batch result, including the original columns and the predicted sentiment.
- **Cached model loading** — the model artifact is loaded once per app process using Streamlit resource caching.

## Application workflow

```mermaid
flowchart TD
    A[Review text or CSV / Excel upload] --> B[Prepare review text]
    B --> C[TF-IDF vectorization]
    C --> D[Trained Linear SVM]
    D --> E[Negative / Neutral / Positive]
    E --> F[Display prediction]
    E --> G[Download batch results as CSV]
```

For batch files, the application combines `title` and `body` when both columns are supplied. If the file contains `text`, that column is used directly. Empty review entries are skipped during prediction.

## Machine learning approach

The training workflow is documented in the project notebook. The deployed artifact contains the selected estimator, the fitted TF-IDF vectorizer, the label mapping, and the selected model name.

### Data preparation

The training notebook reads `P719-Dataset.xlsx`, which contains review titles, star ratings, and review bodies. Its preparation steps include:

1. Removing records without a rating or review body.
2. Retaining valid star ratings from 1 to 5.
3. Removing duplicate records based on title, body, and rating.
4. Trimming extra whitespace and combining the title and body into one text field.
5. Deriving sentiment labels from the star rating:

   | Star rating | Sentiment label |
   |---|---|
   | 1–2 | Negative |
   | 3 | Neutral |
   | 4–5 | Positive |

The prepared data is divided into **70% training, 15% validation, and 15% testing** subsets using stratified splits.

### Text representation and model selection

TF-IDF converts review text into numerical features. The notebook configures the vectorizer with unigram and bigram features, a maximum vocabulary size of 20,000 features, a minimum document frequency of 2, and sublinear term frequency scaling.

Five candidate classifiers are evaluated:

- Logistic Regression
- Random Forest
- Linear SVM
- Multinomial Naive Bayes
- LightGBM

The model selected for deployment is **Linear SVM**. Selection is based on **validation Macro F1**, rather than choosing a model using the held-out test set. The notebook also reports test-set evaluation metrics for model comparison.

> **Interpretation note:** The sentiment labels are derived from star ratings. They are therefore rating-based labels, not independent human annotations of each review's wording.

## Technology stack

| Area | Technologies |
|---|---|
| Application interface | Streamlit |
| Language | Python |
| Data processing | Pandas, NumPy |
| Text features and classifier | scikit-learn (TF-IDF, Linear SVM) |
| Model serialization | Joblib |
| Excel support | openpyxl, xlrd |
| Deployment | Streamlit Community Cloud |

## Repository structure

```text
Customer_Review_Sentiment_Deploy/
├── app.py                   # Streamlit application
├── sentiment_model.pkl      # Trained model, TF-IDF vectorizer, and label mapping
├── requirements.txt         # Runtime dependencies
├── README.md                # Project documentation
├── .gitignore               # Excludes local environments and secrets
└── .streamlit/
    └── config.toml          # Application theme configuration
```

The deployment repository contains the files required to run predictions. The original training notebook, training spreadsheet, and intermediate analysis exports are not required at runtime and are not included in this deployment bundle.

## Getting started

### Prerequisites

- Python installed locally.
- The files in the repository, including `sentiment_model.pkl`.

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Customer_Review_Sentiment_Deploy
```

Replace `<your-repository-url>` with the URL of your GitHub repository.

### 2. Create and activate a virtual environment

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

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

Streamlit will print a local address in the terminal. Open that address in a browser to use the application.

## Input file format

Upload a CSV or Excel file using one of the following formats.

**Option A — separate title and body columns**

| title | body |
|---|---|
| Battery life | The battery lasts all day and works as expected. |
| Delivery | The package arrived late and the box was damaged. |

The `title` column is optional when `body` is present.

**Option B — pre-combined text column**

| text |
|---|
| Battery life. The battery lasts all day and works as expected. |
| Delivery. The package arrived late and the box was damaged. |

Column names must match the names shown above. A file must contain either `body` or `text`.

### Batch output

The downloaded CSV preserves the uploaded columns and adds:

- `Predicted_Sentiment` — the predicted class for each non-empty review.
- `Confidence` — left blank by the deployed Linear SVM model, which does not implement `predict_proba` in this application.

The on-screen table displays up to the first 500 result rows. The CSV download contains the full processed input table.

## Deploying a public application

The application can be deployed using [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud).

1. Push the contents of this deployment folder to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
3. Create an app and select the repository and deployment branch.
4. Set the application entry point to `app.py`.
5. Deploy the application.

Keep `app.py`, `sentiment_model.pkl`, and `requirements.txt` at the repository root. The model path in the application is resolved relative to `app.py`, so moving the model into a different directory requires updating the code accordingly. See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for current setup instructions.

## Model and security considerations

- The serialized model was created with Joblib and must be treated as a trusted executable artifact. Do not replace it with a model file from an unknown source.
- Keep the scikit-learn dependency in `requirements.txt` aligned with the environment used to create the model artifact. Changing serialization-library versions without validating compatibility can cause loading warnings or failures.
- Do not commit credentials, access tokens, or private configuration files. The provided `.gitignore` excludes common local environment files and Streamlit secrets.
- The application reports sentiment predictions, not verified facts about a product, seller, or customer experience. Review predictions should be interpreted in context.

## Notes

This repository is the inference and deployment package. Model training and evaluation are documented separately in the original project notebook. The source training spreadsheet is not needed to run the deployed application.
