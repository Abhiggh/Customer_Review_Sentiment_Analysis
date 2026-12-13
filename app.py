from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# -----------------------------------------------------------------------------
# App configuration and model loading
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ReviewPulse | Customer Sentiment Intelligence",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_model.pkl"


@st.cache_resource(show_spinner="Loading the sentiment model…")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "sentiment_model.pkl was not found beside app.py. "
            "Make sure both files are included in the deployment."
        )
    return joblib.load(MODEL_PATH)


# -----------------------------------------------------------------------------
# Visual design
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

      :root {
        --ink: #17233d;
        --muted: #68758d;
        --line: #e4e9f2;
        --surface: #ffffff;
        --canvas: #f5f7fb;
        --navy: #172544;
        --navy-2: #24365f;
        --violet: #7667ee;
        --cyan: #69d6d0;
        --green: #159b75;
        --red: #d85b68;
        --amber: #bd862e;
      }

      html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
      }
      .stApp {
        background:
          radial-gradient(ellipse at 92% 0%, rgba(118,103,238,.08), transparent 28rem),
          var(--canvas);
        color: var(--ink);
      }
      header[data-testid="stHeader"] { background: rgba(245,247,251,.88); }
      #MainMenu, footer { visibility: hidden; }
      .block-container {
        max-width: 1260px;
        padding-top: 1.6rem;
        padding-bottom: 3.5rem;
      }
      h1, h2, h3, h4 { color: var(--ink); font-family: 'Manrope', sans-serif; letter-spacing: -.035em; }
      p, label, .stCaption { color: var(--muted); }

      /* Brand bar */
      .brandbar {
        display:flex; align-items:center; justify-content:space-between;
        margin: 0 0 1.35rem; padding: .15rem .1rem;
      }
      .brand-lockup { display:flex; align-items:center; gap:.75rem; }
      .brand-mark {
        display:flex; align-items:center; justify-content:center;
        width:42px; height:42px; border-radius:14px;
        color:white; font-family:'Manrope',sans-serif; font-size:1rem; font-weight:800;
        background:linear-gradient(145deg,#8475ff,#5148c8);
        box-shadow:0 8px 18px rgba(91,80,206,.22);
      }
      .brand-name { color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.05rem; font-weight:800; letter-spacing:-.04em; line-height:1.15; }
      .brand-sub { margin-top:3px; color:#8792a7; font-size:.68rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }
      .top-status {
        display:flex; align-items:center; gap:.45rem; padding:.48rem .78rem;
        border:1px solid #dfe9e6; border-radius:999px; background:#fafffd;
        color:#23866c; font-size:.72rem; font-weight:700; letter-spacing:.04em;
      }
      .status-dot { width:7px; height:7px; border-radius:50%; background:#22b588; box-shadow:0 0 0 4px rgba(34,181,136,.12); }

      /* Hero */
      .hero {
        position:relative; overflow:hidden; display:flex; justify-content:space-between; gap:2rem;
        padding:2.35rem 2.5rem; margin-bottom:1.35rem; border-radius:24px;
        background:linear-gradient(115deg,#172544 0%,#24365f 62%,#3b4385 100%);
        box-shadow:0 18px 45px rgba(25,38,73,.16);
      }
      .hero:after {
        content:""; position:absolute; width:360px; height:360px; right:13%; top:-245px;
        border:1px solid rgba(255,255,255,.12); border-radius:50%;
        box-shadow:0 0 0 36px rgba(255,255,255,.025), 0 0 0 72px rgba(255,255,255,.02);
        pointer-events:none;
      }
      .hero-copy { position:relative; z-index:1; max-width:700px; }
      .hero-kicker { display:flex; align-items:center; gap:.55rem; margin-bottom:1rem; color:#b9c7e5; font-size:.7rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }
      .hero-kicker span { display:inline-block; width:22px; height:2px; border-radius:2px; background:var(--cyan); }
      .hero h1 { margin:0; color:#fff !important; font-size:clamp(2rem,4vw,3.15rem); font-weight:800; line-height:1.12; }
      .hero h1 em { color:#83e2dc; font-style:normal; }
      .hero p { max-width:610px; margin:.9rem 0 0; color:#c1cbe0 !important; font-size:.98rem; line-height:1.7; }
      .hero-side { position:relative; z-index:1; align-self:center; min-width:218px; padding:1.05rem 1.15rem; border:1px solid rgba(255,255,255,.15); border-radius:17px; background:rgba(255,255,255,.075); backdrop-filter:blur(8px); }
      .hero-side-label { margin-bottom:.75rem; color:#aab9d9; font-size:.65rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
      .class-row { display:flex; align-items:center; justify-content:space-between; gap:.8rem; margin:.58rem 0; color:#f4f6fd; font-size:.83rem; font-weight:600; }
      .class-left { display:flex; align-items:center; gap:.55rem; }
      .class-dot { width:8px; height:8px; border-radius:50%; }
      .class-dot.positive { background:#63d5ab; }
      .class-dot.neutral { background:#f2c66d; }
      .class-dot.negative { background:#f08491; }
      .class-code { color:#9eadd0; font-size:.68rem; font-weight:700; }

      /* Quick facts */
      .fact-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.85rem; margin:0 0 1.45rem; }
      .fact-card { display:flex; align-items:center; gap:.9rem; padding:1rem 1.1rem; border:1px solid var(--line); border-radius:16px; background:rgba(255,255,255,.88); box-shadow:0 5px 18px rgba(24,39,75,.035); }
      .fact-icon { display:flex; align-items:center; justify-content:center; width:39px; height:39px; border-radius:12px; background:#f0efff; color:#6258d6; font-size:1.05rem; }
      .fact-value { color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.02rem; font-weight:800; line-height:1.2; }
      .fact-label { margin-top:3px; color:#8792a7; font-size:.7rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; }

      /* Workspace headings and Streamlit tabs */
      .workspace-heading { display:flex; align-items:flex-end; justify-content:space-between; margin:1.35rem 0 .65rem; }
      .workspace-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.28rem; font-weight:800; letter-spacing:-.04em; }
      .workspace-note { color:#8994a8; font-size:.77rem; }
      div[data-testid="stTabs"] > div:first-child { border-bottom:1px solid #e2e7f0; gap:.35rem; }
      div[data-testid="stTabs"] button[role="tab"] { padding:.78rem 1.05rem; color:#78849a; font-size:.88rem; font-weight:700; border-radius:11px 11px 0 0; }
      div[data-testid="stTabs"] button[role="tab"] p { color:inherit !important; }
      div[data-testid="stTabs"] button[aria-selected="true"] { color:#564dcc; border-bottom:3px solid #7568e8; background:rgba(118,103,238,.055); }
      div[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color:#7568e8; }
      div[data-testid="stTabs"] [data-baseweb="tab-border"] { background-color:transparent; }

      /* Cards and section labels */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border:1px solid var(--line) !important; border-radius:18px !important;
        background:#fff !important; box-shadow:0 8px 25px rgba(24,39,75,.045);
      }
      .section-title { margin:0 0 .22rem; color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.05rem; font-weight:800; letter-spacing:-.025em; }
      .section-desc { margin:0 0 1rem; color:#8390a5; font-size:.82rem; line-height:1.55; }
      .eyebrow { margin-bottom:.4rem; color:#8278da; font-size:.66rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }

      /* Inputs */
      [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
        border:1px solid #dfe5ef !important; border-radius:11px !important; background:#fbfcfe !important;
        color:#263450 !important; box-shadow:none !important; font-size:.9rem !important;
      }
      [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {
        border-color:#8176ed !important; box-shadow:0 0 0 3px rgba(118,103,238,.12) !important;
      }
      [data-testid="stTextInput"] label, [data-testid="stTextArea"] label, [data-testid="stFileUploader"] label { color:#34425d !important; font-size:.82rem !important; font-weight:700 !important; }
      [data-testid="stTextArea"] textarea { line-height:1.65 !important; }
      [data-testid="stFileUploaderDropzone"] { border:1px dashed #b9c3d5 !important; border-radius:14px !important; background:#f8f9fe !important; }
      [data-testid="stFileUploaderDropzone"] * { color:#65718a !important; }
      [data-testid="stFileUploaderDropzone"] button { border:1px solid #d7dcef !important; border-radius:9px !important; background:#fff !important; color:#5b51ca !important; }

      /* Buttons */
      .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] button {
        min-height:2.8rem; border:0 !important; border-radius:11px !important;
        background:linear-gradient(100deg,#7467e8,#5c53cc) !important; color:#fff !important;
        font-weight:800 !important; box-shadow:0 7px 16px rgba(99,86,211,.2); transition:transform .15s ease, box-shadow .15s ease;
      }
      .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {
        transform:translateY(-1px); box-shadow:0 10px 20px rgba(99,86,211,.27); border:0 !important;
      }
      .stButton > button *, .stDownloadButton > button *, [data-testid="stFormSubmitButton"] button * { color:#fff !important; }

      /* Side information cards */
      .guide-card { height:100%; padding:1.15rem; border:1px solid #e5e8f5; border-radius:17px; background:linear-gradient(145deg,#fff 10%,#f8f8ff 100%); }
      .guide-icon { display:flex; align-items:center; justify-content:center; width:38px; height:38px; margin-bottom:.8rem; border-radius:12px; background:#efedff; font-size:1.05rem; }
      .guide-title { margin-bottom:.38rem; color:#263450; font-family:'Manrope',sans-serif; font-size:.92rem; font-weight:800; }
      .guide-copy { color:#7b879e; font-size:.78rem; line-height:1.65; }
      .guide-step { display:flex; gap:.65rem; margin-top:.82rem; color:#58657e; font-size:.77rem; line-height:1.5; }
      .step-num { display:flex; flex-shrink:0; align-items:center; justify-content:center; width:22px; height:22px; border-radius:8px; background:#efedff; color:#6559d3; font-size:.68rem; font-weight:800; }

      /* Results */
      .result-panel { margin-top:1rem; padding:1.25rem 1.35rem; border:1px solid #e4e8f2; border-radius:17px; background:#fff; box-shadow:0 8px 25px rgba(24,39,75,.045); }
      .result-top { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.8rem; }
      .result-kicker { color:#8994a8; font-size:.67rem; font-weight:800; letter-spacing:.13em; text-transform:uppercase; }
      .sentiment-pill { display:inline-flex; align-items:center; gap:.45rem; padding:.42rem .75rem; border-radius:999px; font-size:.76rem; font-weight:800; }
      .sentiment-pill.positive { color:#137b5b; background:#e8f8f1; }
      .sentiment-pill.neutral { color:#95651c; background:#fff5df; }
      .sentiment-pill.negative { color:#b64554; background:#fff0f1; }
      .result-text { color:#34425d; font-size:.84rem; line-height:1.65; }
      .result-model { color:#8a95a9; font-size:.73rem; }
      .result-model strong { color:#55627b; }

      /* Batch summary */
      .summary-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.7rem; margin:.65rem 0 1rem; }
      .summary-card { padding:.9rem 1rem; border:1px solid #e7eaf2; border-radius:14px; background:#fff; }
      .summary-card .num { color:#263450; font-family:'Manrope',sans-serif; font-size:1.45rem; font-weight:800; }
      .summary-card .lab { color:#8792a7; font-size:.68rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; }
      .summary-card.positive { border-top:3px solid #53c79c; }
      .summary-card.neutral { border-top:3px solid #edc16b; }
      .summary-card.negative { border-top:3px solid #e17d89; }
      [data-testid="stDataFrame"] { border:1px solid #e6eaf2; border-radius:12px; overflow:hidden; }
      [data-testid="stAlert"] { border-radius:12px; }

      .footer-note { margin-top:2.4rem; padding-top:1rem; border-top:1px solid #e5e9f1; color:#9aa4b5; text-align:center; font-size:.7rem; }
      @media (max-width: 760px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .hero { padding:1.6rem; flex-direction:column; }
        .hero-side { width:100%; }
        .fact-grid { grid-template-columns:1fr; }
        .summary-grid { grid-template-columns:1fr; }
        .top-status { display:none; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Reusable helpers
# -----------------------------------------------------------------------------
def combine_title_and_body(title, body):
    title = str(title or "").strip()
    body = str(body or "").strip()
    if title and body:
        return f"{title}. {body}"
    return title or body


def predict_reviews(review_texts, model, vectorizer, id2label):
    features = vectorizer.transform(review_texts)
    predictions = model.predict(features)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        confidence_scores = probabilities.max(axis=1)
    else:
        confidence_scores = [None] * len(predictions)

    return [
        {
            "Predicted_Sentiment": id2label[int(prediction)],
            "Confidence": float(confidence) if confidence is not None else None,
        }
        for prediction, confidence in zip(predictions, confidence_scores)
    ]


def sentiment_class(sentiment):
    return {
        "Positive": "positive",
        "Neutral": "neutral",
        "Negative": "negative",
    }.get(sentiment, "neutral")


def render_result(sentiment, model_name, review_text):
    category = sentiment_class(sentiment)
    safe_preview = escape(review_text.strip())
    if len(safe_preview) > 380:
        safe_preview = safe_preview[:377] + "…"

    st.markdown(
        f"""
        <div class="result-panel">
          <div class="result-top">
            <div class="result-kicker">Analysis complete · Model prediction</div>
            <span class="sentiment-pill {category}">●&nbsp; {escape(sentiment)}</span>
          </div>
          <div class="result-text">“{safe_preview}”</div>
          <div style="height:1px;background:#edf0f5;margin:.9rem 0 .75rem;"></div>
          <div class="result-model">Prediction generated by <strong>{escape(model_name)}</strong>. This model does not provide calibrated probability scores.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def read_uploaded_file(uploaded_file):
    extension = Path(uploaded_file.name).suffix.lower()
    if extension == ".csv":
        return pd.read_csv(uploaded_file)
    if extension == ".xlsx":
        return pd.read_excel(uploaded_file, engine="openpyxl")
    if extension == ".xls":
        return pd.read_excel(uploaded_file, engine="xlrd")
    raise ValueError("Unsupported file type. Upload a CSV or Excel file.")


# -----------------------------------------------------------------------------
# Load trained model
# -----------------------------------------------------------------------------
try:
    artifact = load_model()
    model = artifact["model"]
    vectorizer = artifact["vectorizer"]
    best_model_name = artifact.get("best_model_name", "Selected model")
    id2label = {int(key): value for key, value in artifact["id2label"].items()}
except Exception as error:
    st.error("The sentiment model could not be loaded. Check that the model file is included in the deployment.")
    st.caption(f"Technical detail: {error}")
    st.stop()


# -----------------------------------------------------------------------------
# Application shell
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="brandbar">
      <div class="brand-lockup">
        <div class="brand-mark">R</div>
        <div>
          <div class="brand-name">ReviewPulse</div>
          <div class="brand-sub">Customer sentiment intelligence</div>
        </div>
      </div>
      <div class="top-status"><span class="status-dot"></span> MODEL READY</div>
    </div>
    <section class="hero">
      <div class="hero-copy">
        <div class="hero-kicker"><span></span> CUSTOMER VOICE ANALYTICS</div>
        <h1>Turn customer words<br/>into <em>clear signals.</em></h1>
        <p>Understand the tone behind every review. Classify individual feedback or process an entire review file with one focused workspace.</p>
      </div>
      <div class="hero-side">
        <div class="hero-side-label">Sentiment categories</div>
        <div class="class-row"><div class="class-left"><span class="class-dot positive"></span>Positive</div><span class="class-code">01</span></div>
        <div class="class-row"><div class="class-left"><span class="class-dot neutral"></span>Neutral</div><span class="class-code">02</span></div>
        <div class="class-row"><div class="class-left"><span class="class-dot negative"></span>Negative</div><span class="class-code">03</span></div>
      </div>
    </section>
    <div class="fact-grid">
      <div class="fact-card"><div class="fact-icon">✦</div><div><div class="fact-value">3 classes</div><div class="fact-label">Sentiment detection</div></div></div>
      <div class="fact-card"><div class="fact-icon">⌘</div><div><div class="fact-value">2 workflows</div><div class="fact-label">Single & batch analysis</div></div></div>
      <div class="fact-card"><div class="fact-icon">⇩</div><div><div class="fact-value">CSV · XLSX · XLS</div><div class="fact-label">Batch file formats</div></div></div>
    </div>
    <div class="workspace-heading">
      <div><div class="workspace-title">Analysis workspace</div><div class="workspace-note">Choose a workflow to get started.</div></div>
      <div class="workspace-note">Selected model: <strong style="color:#5d55c9">MODEL_LABEL</strong></div>
    </div>
    """.replace("MODEL_LABEL", escape(best_model_name)),
    unsafe_allow_html=True,
)

single_tab, batch_tab = st.tabs(["✦  Single review", "▤  Batch analysis"])


# -----------------------------------------------------------------------------
# Single review workflow
# -----------------------------------------------------------------------------
with single_tab:
    input_col, guide_col = st.columns([1.55, 0.85], gap="large")

    with input_col:
        st.markdown('<div class="eyebrow">INDIVIDUAL REVIEW</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Analyze a customer review</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Add a review and let the model identify its overall sentiment.</div>', unsafe_allow_html=True)

        with st.container(border=True):
            with st.form("single_review_form", clear_on_submit=False):
                review_title = st.text_input(
                    "Review title · optional",
                    placeholder="e.g. Great quality and fast delivery",
                )
                review_body = st.text_area(
                    "Review text",
                    height=190,
                    placeholder="Paste the customer's review here…",
                    help="The title and review text are combined before prediction.",
                )
                submitted = st.form_submit_button("Analyze sentiment  →", use_container_width=True, type="primary")

    with guide_col:
        st.markdown(
            """
            <div class="guide-card">
              <div class="guide-icon">✧</div>
              <div class="guide-title">A clearer view of feedback</div>
              <div class="guide-copy">ReviewPulse applies the saved text-classification pipeline to the review and returns one of three sentiment labels.</div>
              <div class="guide-step"><span class="step-num">1</span><span><strong>Enter feedback</strong><br/>Add the review text, with an optional title.</span></div>
              <div class="guide-step"><span class="step-num">2</span><span><strong>Run the analysis</strong><br/>The trained TF-IDF and Linear SVM pipeline processes the text.</span></div>
              <div class="guide-step"><span class="step-num">3</span><span><strong>Review the result</strong><br/>See the predicted sentiment category.</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if submitted:
        review_text = combine_title_and_body(review_title, review_body)
        if not review_text:
            st.warning("Enter review text before running the analysis.")
            st.session_state.pop("single_review_result", None)
        else:
            with st.spinner("Analyzing customer feedback…"):
                result = predict_reviews([review_text], model, vectorizer, id2label)[0]
            st.session_state["single_review_result"] = {
                "sentiment": result["Predicted_Sentiment"],
                "review_text": review_text,
            }

    saved_result = st.session_state.get("single_review_result")
    if saved_result:
        st.markdown('<div class="eyebrow" style="margin-top:1.5rem">YOUR RESULT</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Sentiment prediction</div>', unsafe_allow_html=True)
        render_result(saved_result["sentiment"], best_model_name, saved_result["review_text"])


# -----------------------------------------------------------------------------
# Batch analysis workflow
# -----------------------------------------------------------------------------
with batch_tab:
    upload_col, schema_col = st.columns([1.35, 0.9], gap="large")

    with upload_col:
        st.markdown('<div class="eyebrow">BATCH PROCESSING</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Analyze multiple reviews</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Upload a review dataset to classify all non-empty rows in a single run.</div>', unsafe_allow_html=True)
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Upload customer reviews",
                type=["csv", "xlsx", "xls"],
                help="Supported formats: CSV, XLSX and XLS.",
            )
            st.caption("Your original columns are retained. Prediction columns are added to the exported results.")

    with schema_col:
        st.markdown(
            """
            <div class="guide-card">
              <div class="guide-icon">▦</div>
              <div class="guide-title">Prepare your file</div>
              <div class="guide-copy">Use one of the supported column layouts below. Column names are case-sensitive.</div>
              <div class="guide-step"><span class="step-num">A</span><span><strong>body</strong> — required review text<br/><strong>title</strong> — optional review heading</span></div>
              <div class="guide-step"><span class="step-num">B</span><span><strong>text</strong> — one column containing the complete review.</span></div>
              <div class="guide-copy" style="margin-top:.9rem;padding-top:.75rem;border-top:1px solid #eceefa;">Empty review rows are skipped. Results can be downloaded as a CSV file.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if uploaded_file is not None:
        try:
            with st.spinner(f"Reading {uploaded_file.name}…"):
                review_df = read_uploaded_file(uploaded_file).reset_index(drop=True)

            review_texts = None
            if review_df.empty:
                st.warning("The uploaded file contains no rows.")
            elif "body" in review_df.columns:
                bodies = review_df["body"].fillna("").astype(str)
                if "title" in review_df.columns:
                    titles = review_df["title"].fillna("").astype(str)
                    review_texts = [
                        combine_title_and_body(title, body)
                        for title, body in zip(titles, bodies)
                    ]
                else:
                    review_texts = bodies.str.strip().tolist()
            elif "text" in review_df.columns:
                review_texts = review_df["text"].fillna("").astype(str).tolist()
            else:
                st.error("The file must contain either a 'body' column or a 'text' column.")
                review_texts = None

            if review_texts is not None:
                valid_indices = [i for i, text in enumerate(review_texts) if text.strip()]
                if not valid_indices:
                    st.warning("No non-empty review text was found in the uploaded file.")
                else:
                    with st.spinner(f"Classifying {len(valid_indices):,} reviews…"):
                        valid_texts = [review_texts[i] for i in valid_indices]
                        predictions = predict_reviews(valid_texts, model, vectorizer, id2label)

                    output_df = review_df.copy()
                    output_df["Predicted_Sentiment"] = ""
                    output_df["Confidence"] = np.nan

                    for index, result in zip(valid_indices, predictions):
                        output_df.loc[index, "Predicted_Sentiment"] = result["Predicted_Sentiment"]
                        if result["Confidence"] is not None:
                            output_df.loc[index, "Confidence"] = result["Confidence"]

                    counts = output_df.loc[valid_indices, "Predicted_Sentiment"].value_counts()
                    positive_count = int(counts.get("Positive", 0))
                    neutral_count = int(counts.get("Neutral", 0))
                    negative_count = int(counts.get("Negative", 0))

                    st.markdown('<div class="eyebrow" style="margin-top:1.6rem">BATCH SUMMARY</div>', unsafe_allow_html=True)
                    st.markdown('<div class="section-title">Your analysis results</div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class="summary-grid">
                          <div class="summary-card positive"><div class="num">{positive_count:,}</div><div class="lab">Positive reviews</div></div>
                          <div class="summary-card neutral"><div class="num">{neutral_count:,}</div><div class="lab">Neutral reviews</div></div>
                          <div class="summary-card negative"><div class="num">{negative_count:,}</div><div class="lab">Negative reviews</div></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Processed {len(valid_indices):,} of {len(review_df):,} rows. Empty review rows were left unclassified.")
                    st.dataframe(output_df.head(500), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download complete results  ↓",
                        data=output_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="customer_review_sentiment_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

        except ImportError:
            st.error("The Excel reader dependency is missing. Install the packages listed in requirements.txt.")
        except Exception as error:
            st.error("The uploaded file could not be processed. Check its format, encoding and column names.")
            st.caption(f"Technical detail: {error}")


st.markdown(
    '<div class="footer-note">ReviewPulse · Customer Review Sentiment Analysis · Built with Streamlit and machine learning</div>',
    unsafe_allow_html=True,
)
