import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Number of rows
n_rows = 122000

# Generate dates
start_date = datetime(2023, 1, 1)
dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(n_rows)]

# Categories
categories = ['Gaming', 'Vlog', 'Tech', 'Education', 'Music', 'Comedy', 'News', 'Sports']
category_col = [random.choice(categories) for _ in range(n_rows)]

# Devices
devices = ['Mobile', 'Desktop', 'Tablet', 'TV']
device_col = [random.choice(devices) for _ in range(n_rows)]

# Countries
countries = ['USA', 'India', 'UK', 'Canada', 'Australia', 'Germany', 'Brazil']
country_col = [random.choice(countries) for _ in range(n_rows)]

# Generate numerical features
# Views: Log-normal distribution to simulate real world skew
views = np.random.lognormal(mean=10, sigma=2, size=n_rows).astype(int)
views = np.clip(views, 100, 10000000) # Clip to reasonable range

# Likes: Correlated with views
likes = (views * np.random.uniform(0.01, 0.10, size=n_rows)).astype(int)

# Comments: Correlated with views but fewer
comments = (views * np.random.uniform(0.001, 0.02, size=n_rows)).astype(int)

# Video length (minutes)
video_length = np.random.exponential(scale=10, size=n_rows)
video_length = np.clip(video_length, 1, 120).round(2)

# Watch time (minutes): Correlated with views and video length
watch_time = views * video_length * np.random.uniform(0.3, 0.8, size=n_rows)
watch_time = watch_time.round(2)

# Subscribers
subscribers = np.random.randint(1000, 10000000, size=n_rows)

# Ad Revenue (Target): Complex function of views, engagement, category, and country
# Base CPM (Cost Per Mille) varies by country
cpm_map = {'USA': 5.0, 'UK': 4.0, 'Canada': 3.5, 'Australia': 3.5, 'Germany': 3.0, 'India': 1.0, 'Brazil': 1.5}
base_cpm = np.array([cpm_map[c] for c in country_col])

# Category multiplier
cat_mult_map = {'Tech': 1.5, 'Education': 1.2, 'Gaming': 0.8, 'Vlog': 0.9, 'Music': 1.0, 'Comedy': 0.9, 'News': 0.7, 'Sports': 1.1}
cat_mult = np.array([cat_mult_map[c] for c in category_col])

# Calculate revenue with some noise
# Revenue = (Views / 1000) * CPM * Category Multiplier * Random Noise
ad_revenue = (views / 1000) * base_cpm * cat_mult * np.random.uniform(0.8, 1.2, size=n_rows)
ad_revenue = ad_revenue.round(2)

# Create DataFrame
df = pd.DataFrame({
    'video_id': [f'vid_{i}' for i in range(n_rows)],
    'date': dates,
    'views': views,
    'likes': likes,
    'comments': comments,
    'watch_time_minutes': watch_time,
    'video_length_minutes': video_length,
    'subscribers': subscribers,
    'category': category_col,
    'device': device_col,
    'country': country_col,
    'ad_revenue_usd': ad_revenue
})

# Introduce Missing Values (~5%)
for col in ['views', 'likes', 'comments', 'watch_time_minutes', 'subscribers']:
    mask = np.random.rand(n_rows) < 0.05
    df.loc[mask, col] = np.nan

# Introduce Duplicates (~2%)
n_dupes = int(n_rows * 0.02)
dupes = df.sample(n_dupes)
df = pd.concat([df, dupes], ignore_index=True)

# Save to CSV
output_path = 'content_monetization_modeler/data/youtube_data.csv'
df.to_csv(output_path, index=False)
print(f"Dataset generated at {output_path} with shape {df.shape}")
