import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="YouTube Ad Revenue Predictor", layout="wide")

# Load model
@st.cache_resource
def load_model():
    return joblib.load('app/model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Title and Description
st.title("💰 YouTube Ad Revenue Predictor")
st.markdown("""
This app predicts the estimated ad revenue for a YouTube video based on its performance metrics and contextual features.
Adjust the inputs in the sidebar to see how they affect the revenue.
""")

# Sidebar Inputs
st.sidebar.header("Video Metrics")

views = st.sidebar.number_input("Views", min_value=100, max_value=10000000, value=10000, step=1000)
likes = st.sidebar.number_input("Likes", min_value=0, max_value=views, value=int(views * 0.05))
comments = st.sidebar.number_input("Comments", min_value=0, max_value=views, value=int(views * 0.01))
watch_time = st.sidebar.number_input("Watch Time (minutes)", min_value=0.0, value=views * 5.0)
video_length = st.sidebar.number_input("Video Length (minutes)", min_value=1.0, max_value=120.0, value=10.0)
subscribers = st.sidebar.number_input("Subscribers", min_value=1000, max_value=10000000, value=50000)

st.sidebar.header("Contextual Info")
category = st.sidebar.selectbox("Category", ['Gaming', 'Vlog', 'Tech', 'Education', 'Music', 'Comedy', 'News', 'Sports'])
device = st.sidebar.selectbox("Device", ['Mobile', 'Desktop', 'Tablet', 'TV'])
country = st.sidebar.selectbox("Country", ['USA', 'India', 'UK', 'Canada', 'Australia', 'Germany', 'Brazil'])

# Feature Engineering
engagement_rate = (likes + comments) / views if views > 0 else 0

# Create Input DataFrame
input_data = pd.DataFrame({
    'views': [views],
    'likes': [likes],
    'comments': [comments],
    'watch_time_minutes': [watch_time],
    'video_length_minutes': [video_length],
    'subscribers': [subscribers],
    'category': [category],
    'device': [device],
    'country': [country],
    'engagement_rate': [engagement_rate]
})

# Prediction
if st.button("Predict Revenue"):
    prediction = model.predict(input_data)[0]
    
    # Display Result
    st.success(f"Estimated Ad Revenue: **${prediction:,.2f}**")
    
    # Insights
    st.subheader("📊 Insights")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Engagement Rate", f"{engagement_rate:.2%}")
    col2.metric("CPM (Approx)", f"${(prediction / views * 1000):.2f}")
    col3.metric("Revenue per View", f"${(prediction / views):.4f}")
    
    # Visualization: Impact of Views on Revenue (keeping other factors constant)
    st.markdown("### Revenue Projection by Views")
    
    projected_views = np.linspace(views * 0.5, views * 2.0, 50)
    projected_revenues = []
    
    for v in projected_views:
        temp_df = input_data.copy()
        temp_df['views'] = v
        # Assume linear scaling for likes/comments/watch_time for simple projection
        temp_df['likes'] = v * (likes/views)
        temp_df['comments'] = v * (comments/views)
        temp_df['watch_time_minutes'] = v * (watch_time/views)
        temp_df['engagement_rate'] = (temp_df['likes'] + temp_df['comments']) / temp_df['views']
        
        pred = model.predict(temp_df)[0]
        projected_revenues.append(pred)
        
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(projected_views, projected_revenues, color='green')
    ax.axvline(x=views, color='red', linestyle='--', label='Current Views')
    ax.set_xlabel("Views")
    ax.set_ylabel("Estimated Revenue ($)")
    ax.set_title("Projected Revenue vs. Views")
    ax.legend()
    st.pyplot(fig)

st.markdown("---")
st.markdown("### Model Info")
try:
    with open('model_results.txt', 'r') as f:
        results = f.read()
    st.text(results)
except:
    st.info("Model results not available.")
