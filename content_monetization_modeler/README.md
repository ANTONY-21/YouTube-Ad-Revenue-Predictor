# Content Monetization Modeler

## Project Overview
This project aims to build a machine learning model to predict YouTube ad revenue based on video performance metrics (views, likes, comments, watch time) and contextual features (category, device, country). It includes a comprehensive analysis of the dataset and a Streamlit web application for interactive predictions.

## Features
- **Synthetic Dataset**: A realistic synthetic dataset of 122,000 YouTube video records.
- **Exploratory Data Analysis (EDA)**: In-depth analysis of trends, correlations, and distributions.
- **Machine Learning Models**: Comparison of Linear Regression, Ridge, Lasso, Decision Tree, and Random Forest models.
- **Streamlit App**: An interactive web interface to predict ad revenue for new videos.

## Project Structure
```
content_monetization_modeler/
├── app/
│   ├── app.py              # Streamlit application code
│   └── model.pkl           # Trained model (generated after running analysis)
├── data/
│   └── youtube_data.csv    # Dataset (generated)
├── notebooks/
│   └── analysis.py         # Python script for EDA and Model Building
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Setup Instructions

1.  **Clone the repository** (if applicable) or navigate to the project directory.

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Generate Data**:
    If the dataset is missing, run the generation script:
    ```bash
    python3 generate_data.py
    ```

4.  **Run Analysis & Train Model**:
    This script performs EDA, preprocesses data, trains models, and saves the best model for the app.
    ```bash
    python3 notebooks/analysis.py
    ```
    *Check `model_results.txt` for detailed performance metrics.*

5.  **Run Streamlit App**:
    ```bash
    streamlit run app/app.py
    ```

## Model Performance
The models are evaluated using R², RMSE, and MAE. The best performing model is selected and saved for the application.

## Insights
- **Views** are the strongest predictor of ad revenue.
- **Geography** (Country) plays a significant role due to varying CPM rates.
- **Category** also influences revenue potential (e.g., Tech/Finance vs. Vlogs).

## License
This project is for learning purposes.
