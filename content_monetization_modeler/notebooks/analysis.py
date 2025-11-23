import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import os

# Set style
sns.set_style("whitegrid")

# 1. Load Dataset
print("Loading dataset...")
df = pd.read_csv('data/youtube_data.csv')
print(f"Dataset shape: {df.shape}")

# 2. EDA
print("\n--- EDA ---")
print(df.info())
print(df.describe())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicates
print(f"\nDuplicates: {df.duplicated().sum()}")

# Visualize Target Variable
plt.figure(figsize=(10, 6))
sns.histplot(df['ad_revenue_usd'], bins=50, kde=True)
plt.title('Distribution of Ad Revenue (USD)')
plt.savefig('ad_revenue_dist.png')
print("Saved ad_revenue_dist.png")

# Correlations
plt.figure(figsize=(12, 10))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')
print("Saved correlation_matrix.png")

# 3. Preprocessing
print("\n--- Preprocessing ---")
# Remove duplicates
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}")

# Feature Engineering
df['engagement_rate'] = (df['likes'] + df['comments']) / df['views']
print("Created 'engagement_rate' feature")

# Define features and target
X = df.drop(['video_id', 'date', 'ad_revenue_usd'], axis=1)
y = df['ad_revenue_usd']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing Pipeline
numeric_features = ['views', 'likes', 'comments', 'watch_time_minutes', 'video_length_minutes', 'subscribers', 'engagement_rate']
categorical_features = ['category', 'device', 'country']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 4. Model Building & Evaluation
print("\n--- Model Building ---")

models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 for speed
}

results = {}
best_model_name = ""
best_r2 = -float('inf')
best_model = None

for name, model in models.items():
    print(f"Training {name}...")
    clf = Pipeline(steps=[('preprocessor', preprocessor),
                          ('classifier', model)])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    results[name] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
    print(f"{name} - R2: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_model = clf

print(f"\nBest Model: {best_model_name} with R2: {best_r2:.4f}")

# 5. Save Model
joblib.dump(best_model, 'app/model.pkl')
print("Saved best model to ../app/model.pkl")

# Save results to file
with open('model_results.txt', 'w') as f:
    for name, metrics in results.items():
        f.write(f"{name}:\n")
        for metric, value in metrics.items():
            f.write(f"  {metric}: {value:.4f}\n")
        f.write("\n")
