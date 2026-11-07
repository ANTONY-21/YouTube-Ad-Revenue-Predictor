"""Streamlit front-end for the ad-revenue model.

Runs from any working directory:

    streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# --- Paths (resolved from __file__, so cwd does not matter) ---
PKG_DIR = Path(__file__).resolve().parent.parent
# The pickled pipeline holds a reference to features.add_engagement_rate, so
# that module has to be importable before joblib.load() runs.
sys.path.insert(0, str(PKG_DIR))

MODEL_PATH = PKG_DIR / 'app' / 'model.pkl'
META_PATH = PKG_DIR / 'app' / 'model_meta.json'
RESULTS_PATH = PKG_DIR / 'model_results.txt'

st.set_page_config(page_title="YouTube Ad Revenue Predictor", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding='utf-8'))
    return model, meta


try:
    model, meta = load_model()
except FileNotFoundError:
    st.error(
        "Model not found. Train it first:\n\n"
        "```\npython notebooks/analysis.py\n```"
    )
    st.stop()
except Exception as e:  # noqa: BLE001 - surface anything else to the user
    st.error(f"Error loading model: {e}")
    st.stop()

ranges = meta['numeric_ranges']
categories = meta['categories']


def bounded_input(label, key, step=None, decimals=0):
    """A number_input whose bounds come from the training data, widened 5x.

    Bounds are fixed constants -- never another widget's live value, which is
    what made the previous version raise StreamlitValueAboveMaxError whenever
    the user lowered a driving field after raising a dependent one.
    """
    r = ranges[key]
    lo, hi, med = r['min'], r['max'], r['median']
    span = hi - lo
    widened_lo = max(0.0, lo - 2 * span)
    widened_hi = hi + 4 * span
    if decimals == 0:
        return st.sidebar.number_input(
            label,
            min_value=int(widened_lo), max_value=int(widened_hi),
            value=int(round(med)), step=int(step or max(1, span // 100)),
        )
    return st.sidebar.number_input(
        label,
        min_value=float(widened_lo), max_value=float(widened_hi),
        value=float(round(med, decimals)), step=float(step or span / 100),
    )


st.title("💰 YouTube Ad Revenue Predictor")
st.markdown(
    "Predicts estimated ad revenue for a YouTube video from its performance "
    "metrics and contextual features. Adjust the sidebar inputs to see the effect."
)
st.info("This educational model was trained on synthetic data. Its estimates and "
        "test scores do not establish real YouTube revenue or support financial decisions.")

# --- Sidebar inputs ---
st.sidebar.header("Video Metrics")
views = bounded_input("Views", 'views')
likes = bounded_input("Likes", 'likes')
comments = bounded_input("Comments", 'comments')
watch_time = bounded_input("Watch Time (minutes)", 'watch_time_minutes', decimals=2)
video_length = bounded_input("Video Length (minutes)", 'video_length_minutes', decimals=2)
subscribers = bounded_input("Subscribers", 'subscribers')

st.sidebar.header("Contextual Info")
# Options come from model_meta.json, written at training time, so they cannot
# drift away from the categories the encoder actually saw.
category = st.sidebar.selectbox("Category", categories['category'])
device = st.sidebar.selectbox("Device", categories['device'])
country = st.sidebar.selectbox("Country", categories['country'])

# engagement_rate is computed inside the pipeline, so it is not supplied here.
input_data = pd.DataFrame({
    'views': [views],
    'likes': [float(likes)],
    'comments': [float(comments)],
    'watch_time_minutes': [watch_time],
    'video_length_minutes': [video_length],
    'subscribers': [subscribers],
    'category': [category],
    'device': [device],
    'country': [country],
})

# --- Extrapolation guard ---
# Several columns span a very narrow band in the training data (views is
# roughly 9.5k-10.5k). Predictions outside that band are extrapolation, and
# the model has no basis for them.
out_of_range = [
    (key, ranges[key]['min'], ranges[key]['max'], value)
    for key, value in [
        ('views', views), ('likes', likes), ('comments', comments),
        ('watch_time_minutes', watch_time),
        ('video_length_minutes', video_length), ('subscribers', subscribers),
    ]
    if not (ranges[key]['min'] <= value <= ranges[key]['max'])
]

if out_of_range:
    lines = "\n".join(
        f"- **{k}** = {v:,.2f} — trained range is {lo:,.2f} to {hi:,.2f}"
        for k, lo, hi, v in out_of_range
    )
    st.warning(
        "Some inputs fall outside the range the model was trained on. "
        "These predictions are extrapolation and should not be trusted:\n\n" + lines
    )

if st.button("Predict Revenue"):
    prediction = float(model.predict(input_data)[0])
    st.success(f"Estimated Ad Revenue: **${prediction:,.2f}**")
    if prediction < 0:
        st.warning("The model returned a negative value, which is not a meaningful revenue estimate. "
                   "It has not been silently changed; review the inputs and model limitations.")

    st.subheader("📊 Insights")
    col1, col2, col3 = st.columns(3)
    engagement_rate = (likes + comments) / views if views else 0.0
    col1.metric("Engagement Rate", f"{engagement_rate:.2%}")
    # Revenue per 1000 views is RPM (creator side), not CPM (advertiser side).
    col2.metric("RPM (revenue / 1000 views)",
                f"${prediction / views * 1000:.2f}" if views else "n/a")
    col3.metric("Revenue per View", f"${prediction / views:.4f}" if views else "n/a")

    # Sweep watch time across its observed range. Watch time is the dominant
    # driver in this dataset, and sweeping within the trained range keeps the
    # whole curve in-distribution.
    st.markdown("### Revenue vs. Watch Time")
    wt_lo, wt_hi = ranges['watch_time_minutes']['min'], ranges['watch_time_minutes']['max']
    sweep = np.linspace(wt_lo, wt_hi, 60)

    grid = pd.concat([input_data] * len(sweep), ignore_index=True)
    grid['watch_time_minutes'] = sweep
    projected = model.predict(grid)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(sweep, projected, color='green', label='Predicted revenue')
    ax.axvline(x=watch_time, color='red', linestyle='--', label='Current watch time')
    ax.set_xlabel("Watch time (minutes)")
    ax.set_ylabel("Estimated revenue ($)")
    ax.set_title("Projected Revenue vs. Watch Time")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.markdown("---")
st.markdown("### Model Info")
st.markdown(
    f"**Selected model:** {meta['best_model']}  |  "
    f"**Test R²:** {meta['metrics']['R2']:.4f}  |  "
    f"**Test RMSE:** {meta['metrics']['RMSE']:.2f}  |  "
    f"**Trained on:** {meta['trained_rows']:,} rows"
)

with st.expander("Top features"):
    st.table(
        pd.DataFrame(
            {'feature': list(meta['top_features']),
             'importance': list(meta['top_features'].values())}
        )
    )

with st.expander("Full model comparison"):
    try:
        st.text(RESULTS_PATH.read_text(encoding='utf-8'))
    except FileNotFoundError:
        st.info("Model results not available. Run notebooks/analysis.py first.")
