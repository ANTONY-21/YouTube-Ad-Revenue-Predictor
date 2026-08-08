"""Shared feature-engineering helpers.

This module is imported by both `notebooks/analysis.py` and `app/app.py`.
It must stay importable under the name `features`, because the trained
pipeline pickles a reference to `add_engagement_rate` rather than the
function body -- joblib.load() resolves that reference on load.
"""

RAW_NUMERIC = [
    'views',
    'likes',
    'comments',
    'watch_time_minutes',
    'video_length_minutes',
    'subscribers',
]

# Only these three carry missing values in the source data.
IMPUTE_NUMERIC = ['likes', 'comments', 'watch_time_minutes']

CATEGORICAL = ['category', 'device', 'country']

TARGET = 'ad_revenue_usd'

# Dropped before modelling: an identifier and a timestamp with no signal.
DROP_COLUMNS = ['video_id', 'date']


def add_engagement_rate(df):
    """Add (likes + comments) / views.

    Runs *after* imputation in the pipeline, so it never sees a NaN and never
    propagates one. Guarded against division by zero even though the source
    data has no zero-view rows.
    """
    out = df.copy()
    views = out['views'].where(out['views'] != 0)
    out['engagement_rate'] = ((out['likes'] + out['comments']) / views).fillna(0.0)
    return out
