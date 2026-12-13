from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------
# Load the trained model and TF-IDF vectorizer
# ---------------------------------------------------

MODEL_PATH = Path(__file__).resolve().parent / "sentiment_model.pkl"


@st.cache_resource(show_spinner="Loading the sentiment model...")
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "sentiment_model.pkl was not found. "
            "Run Section 10.1 in the notebook first."
        )

    artifact = joblib.load(MODEL_PATH)

    return artifact


# ---------------------------------------------------
# Page configuration
# ---------------------------------------------------

st.set_page_config(
    page_icon="💬",
    layout="wide"
)


# ---------------------------------------------------
# Application Styling
# ---------------------------------------------------

st.markdown(
    """
    <style>

    :root {
        --ink: #183247;
        --muted: #607482;
        --sky: #edf6f4;
        --coral: #e96854;
        --teal: #087f73;
        --panel: #ffffff;
        --line: #d8e6e2;
    }

    /* Main background */

    .stApp {
        background:
            radial-gradient(
                circle at 88% 4%,
                #d9efeb 0,
                transparent 28rem
            ),
            linear-gradient(
                135deg,
                #f7fbfa 0%,
                var(--sky) 100%
            );
    }

    /* Page width */

    .block-container {
        max-width: 1120px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    /* Headings and text */

    h1, h2, h3, label, p {
        color: var(--ink) !important;
    }

    h1, h2, h3 {
        font-family: Georgia, serif;
    }

    h1 {
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.25rem;
    }

    /* Containers */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.85) !important;
        border: 1px solid var(--line) !important;
        border-radius: 18px;
        padding: 1.1rem 1.25rem 0.75rem;
        box-shadow: 0 14px 35px rgba(24, 50, 71, 0.07);
    }

    /* Text input and review box */

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background-color: #ffffff !important;
        color: var(--ink) !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px !important;
        box-shadow: none !important;
    }

    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: #758895 !important;
        opacity: 1;
    }

    /* Input focus */

    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border: 1px solid var(--teal) !important;
        box-shadow: 0 0 0 2px rgba(8, 127, 115, 0.12) !important;
    }

    /* File uploader */

    [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important;
        border: 1px dashed #b8cbc7 !important;
        border-radius: 14px !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: var(--ink) !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: var(--coral) !important;
        color: #ffffff !important;
        border: 0 !important;
        border-radius: 9px !important;
    }

    [data-testid="stFileUploaderDropzone"] button * {
        color: #ffffff !important;
    }

    [data-testid="stFileUploader"] small {
        color: var(--muted) !important;
    }

    /* Analyze, submit and download buttons */

    .stButton > button,
    .stDownloadButton > button,
    [data-testid="stFormSubmitButton"] button {
        width: 100%;
        border: 0 !important;
        border-radius: 12px !important;
        background: var(--coral) !important;
        color: #ffffff !important;
        font-weight: 800;
        padding: 0.7rem 1rem;
        box-shadow: 0 8px 18px rgba(233, 104, 84, 0.25);
    }

    .stButton > button *,
    .stDownloadButton > button *,
    [data-testid="stFormSubmitButton"] button * {
        color: #ffffff !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    [data-testid="stFormSubmitButton"] button:hover {
        background: #c95342 !important;
        color: #ffffff !important;
        border: 0 !important;
    }

    /* Warning and notification boxes */

    [data-testid="stAlert"] {
        background: #fff7ed !important;
        border: 1px solid #f1d5b7 !important;
        border-radius: 12px !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div {
        color: var(--ink) !important;
    }

    /* Success message */

    [data-testid="stAlert"][kind="success"] {
        background: #eaf7ef !important;
        border-color: #b8dfc5 !important;
    }

    /* Error message */

    [data-testid="stAlert"][kind="error"] {
        background: #fff0ef !important;
        border-color: #f0c5c0 !important;
    }

    /* Info message */

    [data-testid="stAlert"][kind="info"] {
        background: #edf5ff !important;
        border-color: #c8ddf5 !important;
    }

    /* Metrics */

    [data-testid="stMetric"] {
        background: #f2f8f6 !important;
        border-left: 4px solid var(--teal);
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }

    [data-testid="stMetric"] label,
    [data-testid="stMetric"] div {
        color: var(--ink) !important;
    }

    /* Dataframe */

    [data-testid="stDataFrame"] {
        background: #ffffff !important;
    }

    /* Expander */

    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.8);
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------
# Load Model
# ---------------------------------------------------

try:

    artifact = load_model()

    model = artifact["model"]
    vectorizer = artifact["vectorizer"]

    best_model_name = artifact.get(
        "best_model_name",
        "Selected model"
    )

    id2label = {
        int(key): value
        for key, value in artifact["id2label"].items()
    }

except Exception as error:

    st.error("The saved sentiment model could not be loaded.")
    st.exception(error)

    st.stop()


# ---------------------------------------------------
# Prediction Function
# ---------------------------------------------------

def predict_reviews(review_texts):

    features = vectorizer.transform(review_texts)

    predictions = model.predict(features)

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)

        confidence_scores = probabilities.max(axis=1)

    else:

        confidence_scores = [None] * len(predictions)

    results = []

    for prediction, confidence in zip(
        predictions,
        confidence_scores
    ):

        results.append({
            "Predicted_Sentiment": id2label[int(prediction)],
            "Confidence": (
                float(confidence)
                if confidence is not None
                else None
            )
        })

    return results


# ---------------------------------------------------
# Combine Review Title and Body
# ---------------------------------------------------

def combine_title_and_body(title, body):

    title = str(title or "").strip()
    body = str(body or "").strip()

    if title and body:
        return f"{title}. {body}"

    return title or body


# ---------------------------------------------------
# Title
# ---------------------------------------------------


st.title("Customer review sentiment")

st.write(
    "Explore the tone behind customer feedback. "
    "Enter a review or upload a CSV/Excel file "
    "to classify feedback as Negative, Neutral or Positive."
)

st.caption(f"Selected model: {best_model_name}")


# ---------------------------------------------------
# User Input and Prediction
# ---------------------------------------------------

single_tab, batch_tab = st.tabs(
    ["Single Review", "Batch File Analysis"]
)


# ---------------------------------------------------
# Single Review Analysis
# ---------------------------------------------------

with single_tab:

    st.subheader("Analyze one customer review")

    with st.container(border=True):

        with st.form("single_review_form"):

            review_title = st.text_input(
                "Review title (optional)"
            )

            review_body = st.text_area(
                "Customer review",
                height=170,
                placeholder="Write or paste the customer review here..."
            )

            submitted = st.form_submit_button(
                "Analyze sentiment"
            )

    if submitted:

        review_text = combine_title_and_body(
            review_title,
            review_body
        )

        if not review_text:

            st.warning("Please enter a customer review.")

        else:

            with st.spinner("Analyzing customer feedback..."):

                result = predict_reviews([review_text])[0]

            sentiment = result["Predicted_Sentiment"]

            confidence = result["Confidence"]

            st.subheader("Prediction result")

            if sentiment == "Positive":

                st.success(
                    f"Predicted sentiment: {sentiment}"
                )

            elif sentiment == "Negative":

                st.error(
                    f"Predicted sentiment: {sentiment}"
                )

            else:

                st.info(
                    f"Predicted sentiment: {sentiment}"
                )

            if confidence is not None:

                metric_col1, metric_col2 = st.columns(2)

                with metric_col1:

                    st.metric(
                        "Model confidence",
                        f"{confidence * 100:.2f}%"
                    )

                with metric_col2:

                    st.metric(
                        "Selected model",
                        best_model_name
                    )

            else:

                st.caption(
                    "This model does not provide calibrated "
                    "probability scores, so a confidence "
                    "percentage is not displayed."
                )


# ---------------------------------------------------
# Batch CSV and Excel Analysis
# ---------------------------------------------------

with batch_tab:

    st.subheader("Analyze multiple customer reviews")

    st.write(
        "Upload a CSV or Excel file containing a `body` "
        "column and an optional `title` column. "
        "You can also upload a file with a pre-combined "
        "`text` column."
    )

    uploaded_file = st.file_uploader(
        "Choose a review file",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded_file is not None:

        try:

            file_extension = Path(
                uploaded_file.name
            ).suffix.lower()

            # Read CSV or Excel

            if file_extension == ".csv":

                review_df = pd.read_csv(uploaded_file)

            elif file_extension == ".xlsx":

                review_df = pd.read_excel(uploaded_file)

            elif file_extension == ".xls":

                review_df = pd.read_excel(
                    uploaded_file,
                    engine="xlrd"
                )

            else:

                st.error(
                    "Please upload a CSV or Excel file."
                )

                st.stop()

            # Prepare review text

            if "body" in review_df.columns:

                bodies = (
                    review_df["body"]
                    .fillna("")
                    .astype(str)
                )

                if "title" in review_df.columns:

                    titles = (
                        review_df["title"]
                        .fillna("")
                        .astype(str)
                    )

                    review_texts = [
                        combine_title_and_body(title, body)
                        for title, body in zip(titles, bodies)
                    ]

                else:

                    review_texts = bodies.str.strip().tolist()

            elif "text" in review_df.columns:

                review_texts = (
                    review_df["text"]
                    .fillna("")
                    .astype(str)
                    .tolist()
                )

            else:

                st.error(
                    "The file must contain either a "
                    "'body' column or a 'text' column."
                )

                st.stop()

            # Find non-empty reviews

            valid_indices = [
                index
                for index, text in enumerate(review_texts)
                if text.strip()
            ]

            if not valid_indices:

                st.warning(
                    "No review text was found in the uploaded file."
                )

            else:

                # Predict sentiment

                with st.spinner(
                    f"Analyzing {len(valid_indices)} reviews..."
                ):

                    valid_texts = [
                        review_texts[index]
                        for index in valid_indices
                    ]

                    predictions = predict_reviews(valid_texts)

                # Store predictions

                output_df = review_df.copy()

                output_df["Predicted_Sentiment"] = ""

                output_df["Confidence"] = np.nan

                for index, result in zip(
                    valid_indices,
                    predictions
                ):

                    output_df.loc[
                        index,
                        "Predicted_Sentiment"
                    ] = result["Predicted_Sentiment"]

                    if result["Confidence"] is not None:

                        output_df.loc[
                            index,
                            "Confidence"
                        ] = result["Confidence"]

                # Display results

                st.success(
                    f"Completed {len(valid_indices)} review predictions."
                )

                st.subheader("Sentiment Analysis Results")

                st.dataframe(
                    output_df.head(100),
                    use_container_width=True
                )

                # Download results as CSV

                st.download_button(
                    "Download sentiment results",

                    data=output_df.to_csv(
                        index=False
                    ).encode("utf-8-sig"),

                    file_name="customer_review_sentiment_results.csv",

                    mime="text/csv"
                )

        except ImportError:

            st.error(
                "To read old .xls files, install xlrd using: "
                "pip install xlrd"
            )

        except Exception as error:

            st.error(
                "The uploaded file could not be processed. "
                "Check its format and columns."
            )

            st.exception(error)
