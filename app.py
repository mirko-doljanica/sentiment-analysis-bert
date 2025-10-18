# app.py — Streamlit demo for your IMDb sentiment model (robust output handling)

from pathlib import Path
import json
import time
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

ART_DIR = Path("artifacts") / "distilbert-imdb"
META_FILE = Path("artifacts") / "meta.json"

st.set_page_config(page_title="IMDb Sentiment (DistilBERT)", layout="wide")
st.title("🎬 IMDb Sentiment Classifier (DistilBERT)")
st.caption("Type a review or upload a CSV. Model: your fine-tuned DistilBERT on IMDb.")

# ---------------- Utils ----------------
def coerce_pred(x):
    """
    Hugging Face pipeline can return:
      - dict                     (single text)
      - list[dict]               (single text or batch)
      - list[list[dict]]         (if top_k is used)
    This function normalizes to a single dict with keys 'label', 'score'.
    """
    if isinstance(x, dict):
        return x
    if isinstance(x, list):
        if not x:
            return {"label": "UNKNOWN", "score": 0.0}
        if isinstance(x[0], dict):
            return x[0]
        if isinstance(x[0], list) and x[0] and isinstance(x[0][0], dict):
            return x[0][0]
    return {"label": "UNKNOWN", "score": 0.0}

def pos_prob_from(label: str, score: float) -> float:
    return score if label.upper().startswith("POS") else (1.0 - score)

def coerce_pred(x):
    if isinstance(x, dict):
        pred = x
    elif isinstance(x, list):
        if not x:
            pred = {"label": "UNKNOWN", "score": 0.0}
        elif isinstance(x[0], dict):
            pred = x[0]
        elif isinstance(x[0], list) and x[0] and isinstance(x[0][0], dict):
            pred = x[0][0]
        else:
            pred = {"label": "UNKNOWN", "score": 0.0}
    else:
        pred = {"label": "UNKNOWN", "score": 0.0}

    # ✅ Map model labels to readable names
    label_map = {"LABEL_0": "Negative", "LABEL_1": "Positive"}
    if pred.get("label") in label_map:
        pred["label"] = label_map[pred["label"]]
    return pred

# ---------------- Load model/artifacts ----------------
@st.cache_resource(show_spinner=False)
def load_model():
    if not ART_DIR.exists():
        st.error(f"Artifacts not found at {ART_DIR}. Run training first.")
        st.stop()
    tok = AutoTokenizer.from_pretrained(ART_DIR)
    mdl = AutoModelForSequenceClassification.from_pretrained(ART_DIR)
    # Do NOT set top_k so we get simple dicts/lists
    pipe = pipeline("sentiment-analysis", model=mdl, tokenizer=tok)
    return pipe

@st.cache_resource(show_spinner=False)
def load_meta():
    if META_FILE.exists():
        with open(META_FILE) as f:
            return json.load(f)
    return {}

pipe = load_model()
meta = load_meta()

with st.sidebar:
    st.subheader("Model info")
    if meta:
        st.json(meta, expanded=False)
    st.markdown(f"**Artifacts:** `{ART_DIR.as_posix()}`")

# ================= Single text =================
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Single review")
    txt = st.text_area(
        "Write/paste a movie review",
        height=150,
        placeholder="e.g., I loved the beginning, but the rest of the movie was terrible.",
    )
    if st.button("Predict sentiment"):
        if not txt.strip():
            st.warning("Please enter some text.")
        else:
            t0 = time.time()
            raw = pipe(txt)         # may be dict or list
            out = coerce_pred(raw)  # always a dict
            dur = time.time() - t0

            label = out.get("label", "UNKNOWN")
            score = float(out.get("score", 0.0))
            ppos = pos_prob_from(label, score)

            st.metric("Prediction", label, f"{score:0.3f} prob")
            st.caption(f"Inference time: {dur*1000:,.0f} ms")
            st.progress(ppos)

            with st.expander("Raw output"):
                st.write(raw)

# ================= Batch CSV =================
with col2:
    st.subheader("Batch CSV")
    st.caption("CSV must have a `text` column. If there’s a `date` column, we’ll chart trends.")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("CSV must include a `text` column.")
        else:
            st.dataframe(df.head(), use_container_width=True)
            if st.button("Run batch prediction"):
                rows = []
                # process in chunks to keep memory modest
                for i in range(0, len(df), 64):
                    batch_texts = df["text"].iloc[i:i+64].tolist()
                    raw_list = pipe(batch_texts)  # list[...] or list[list[...]] if top_k
                    for r in raw_list:
                        o = coerce_pred(r)
                        label = o.get("label", "UNKNOWN")
                        score = float(o.get("score", 0.0))
                        rows.append((label, score, pos_prob_from(label, score)))

                out = df.copy()
                out["label"] = [r[0] for r in rows]
                out["score"] = [r[1] for r in rows]
                out["pos_prob"] = [r[2] for r in rows]

                st.success("Predictions complete.")
                st.dataframe(out.head(20), use_container_width=True)

                csv_bytes = out.to_csv(index=False).encode("utf-8")
                st.download_button("Download predictions.csv", csv_bytes, "predictions.csv", "text/csv")

                # Optional trend if date column provided
                if "date" in out.columns:
                    try:
                        tmp = out.copy()
                        tmp["date"] = pd.to_datetime(tmp["date"])
                        daily = tmp.set_index("date")["pos_prob"].resample("D").mean().dropna()
                        st.subheader("Sentiment trend over time")
                        st.line_chart(daily, use_container_width=True)
                    except Exception as e:
                        st.info(f"Could not chart trend (date parsing issue): {e}")