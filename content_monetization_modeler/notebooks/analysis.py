"""EDA + model building for the Content Monetization Modeler.

Runs from any working directory -- all paths resolve from this file's location.

    python notebooks/analysis.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm, shapiro
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --- Paths (resolved from __file__, so cwd does not matter) ---
PKG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_DIR.parent
sys.path.insert(0, str(PKG_DIR))

from features import (  # noqa: E402
    CATEGORICAL,
    DROP_COLUMNS,
    IMPUTE_NUMERIC,
    TARGET,
    add_engagement_rate,
)

DATA_PATH = REPO_ROOT / 'youtube_ad_revenue_dataset.csv'
REPORTS_DIR = PKG_DIR / 'reports'
MODEL_PATH = PKG_DIR / 'app' / 'model.pkl'
META_PATH = PKG_DIR / 'app' / 'model_meta.json'
RESULTS_PATH = PKG_DIR / 'model_results.txt'

REPORTS_DIR.mkdir(exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)

RANDOM_STATE = 42
sns.set_style("whitegrid")

# ---------------------------------------------------------------- 1. Load
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")

# ---------------------------------------------------------------- 2. EDA
print("\n--- EDA ---")
df.info()
print(df.describe())

print("\nMissing values:")
missing = df.isnull().sum()
print(pd.DataFrame({'n_missing': missing, 'pct': (missing / len(df) * 100).round(2)}))

print(f"\nDuplicates: {df.duplicated().sum()}")

# Target distribution
plt.figure(figsize=(10, 6))
sns.histplot(df[TARGET], bins=50, kde=True)
plt.title('Distribution of Ad Revenue (USD)')
plt.xlabel('Ad revenue (USD)')
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'ad_revenue_dist.png', dpi=110)
plt.close()
print("Saved reports/ad_revenue_dist.png")

# The target is near-symmetric, so no log transform is applied. Recorded here
# because it is the kind of thing that is easy to assume the other way round.
print(f"Target skew (raw): {df[TARGET].skew():.4f}")
print(f"Target skew (log1p): {np.log1p(df[TARGET]).skew():.4f}")

# Correlations
plt.figure(figsize=(12, 10))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'correlation_matrix.png', dpi=110)
plt.close()
print("Saved reports/correlation_matrix.png")

print("\nCorrelation with target:")
print(numeric_df.corr()[TARGET].drop(TARGET).sort_values(ascending=False).to_string())

# --------------------------------------------------- 2b. Outlier detection
# Tukey's rule: a point is an outlier if it falls outside
# [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
print("\n--- Outlier detection (IQR rule) ---")

OUTLIER_COLUMNS = [
    'views', 'likes', 'comments', 'watch_time_minutes',
    'video_length_minutes', 'subscribers', TARGET,
]

# Reference values for the two shapes present in this data, derived rather than
# hardcoded so the arithmetic is auditable.
#
# Normal: Q3 = 0.6745 sigma, so IQR = 1.3490 sigma and the upper fence sits at
# Q3 + 1.5*IQR = 2.6980 sigma. The share beyond both fences is fixed.
_NORMAL_Q3 = norm.ppf(0.75)
_NORMAL_FENCE = _NORMAL_Q3 + 1.5 * (2 * _NORMAL_Q3)
NORMAL_FLAG_RATE = 2 * norm.sf(_NORMAL_FENCE) * 100

# Uniform on [a, b]: sigma = (b - a)/sqrt(12), and the extreme value is
# (b - a)/2 away from the mean, i.e. sqrt(3) sigma. That is inside the 2.698
# sigma fence, so a uniform column cannot produce an IQR outlier.
UNIFORM_MAX_Z = np.sqrt(3.0)

# Shapiro-Wilk is only valid up to ~5,000 observations, so it runs on a sample.
SHAPIRO_SAMPLE = 5000

# Excess kurtosis: 0.0 for a normal, -1.2 for a uniform. The two are far enough
# apart that a loose band separates them unambiguously on 122k rows.
KURTOSIS_TOLERANCE = 0.3


def classify_shape(kurtosis):
    """Name a distribution from its excess kurtosis.

    Only distinguishes the cases this dataset actually contains; anything else
    is reported as 'other' rather than being forced into a label it does not fit.
    """
    if abs(kurtosis - 0.0) < KURTOSIS_TOLERANCE:
        return 'normal'
    if abs(kurtosis - (-1.2)) < KURTOSIS_TOLERANCE:
        return 'uniform'
    return 'other'

outlier_rows = []
for col in OUTLIER_COLUMNS:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    series = df[col].dropna()
    mask = (df[col] < lower) | (df[col] > upper)
    n = int(mask.sum())
    outlier_rows.append({
        'column': col,
        'Q1': q1, 'Q3': q3, 'IQR': iqr,
        'lower_fence': lower, 'upper_fence': upper,
        'n_outliers': n,
        # Denominator is the non-null count: a NaN is missing, not an outlier.
        'pct': round(n / series.count() * 100, 3),
        # Excess kurtosis identifies the distribution, which in turn explains
        # the outlier count. See the interpretation printed below.
        'kurtosis': series.kurtosis(),
        'shape': classify_shape(series.kurtosis()),
    })

outlier_summary = pd.DataFrame(outlier_rows).set_index('column')
print(outlier_summary.round(3).to_string())

# Why those counts are what they are, rather than a coincidence.
#
# The 1.5*IQR fences sit at a fixed multiple of sigma that depends only on the
# distribution's shape, so the shape fully determines how many points can be
# flagged:
#   - Normal:  Q1/Q3 = -/+0.6745 sigma, so the fences land at +/-2.698 sigma
#              and flag NORMAL_FLAG_RATE of all points by construction.
#   - Uniform: the most extreme value possible is only 1.732 sigma from the
#              mean -- inside the fences -- so the count is necessarily zero,
#              at any sample size.
print("\nWhy those counts: the IQR rule flags a fixed share of a distribution,")
print("so the shape determines the count before any data quality question.")
print(f"  Under a normal distribution the rule flags {NORMAL_FLAG_RATE:.3f}% by construction.")
print(f"  Under a uniform distribution it flags 0% -- max |z| is {UNIFORM_MAX_Z:.3f}, "
      "inside the fences.")

for row in outlier_rows:
    col, shape = row['column'], row['shape']
    if shape == 'normal':
        stat, pvalue = shapiro(
            df[col].dropna().sample(SHAPIRO_SAMPLE, random_state=RANDOM_STATE)
        )
        print(f"  {col:22s} kurtosis {row['kurtosis']:+.3f} -> normal "
              f"(Shapiro-Wilk p={pvalue:.3f} on {SHAPIRO_SAMPLE:,} rows); "
              f"flagged {row['pct']:.3f}% vs {NORMAL_FLAG_RATE:.3f}% expected")
    elif shape == 'uniform':
        print(f"  {col:22s} kurtosis {row['kurtosis']:+.3f} -> uniform; "
              f"flagged {row['pct']:.3f}% vs 0% expected")
    else:
        print(f"  {col:22s} kurtosis {row['kurtosis']:+.3f} -> {shape}; "
              f"flagged {row['pct']:.3f}%")

# Boxplots. Each column is standardised first so all seven fit on one axis --
# subscribers runs to six figures while engagement columns sit near zero, and
# without scaling the small ones collapse into a flat line.
standardised = (
    (df[OUTLIER_COLUMNS] - df[OUTLIER_COLUMNS].mean()) / df[OUTLIER_COLUMNS].std()
)
plt.figure(figsize=(12, 6))
sns.boxplot(data=standardised, orient='h', color='#4c72b0', fliersize=1)
plt.title('Outlier check - all numeric columns (standardised)')
plt.xlabel('Standard deviations from the mean')
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'outliers_boxplot.png', dpi=110)
plt.close()
print("Saved reports/outliers_boxplot.png")

# Deliberately detect-and-report, not detect-and-remove.
#
# These tails are not data-entry errors. The target is an exact linear function
# of views, likes, comments and watch time, so a row in the tail of `likes` sits
# exactly on the same surface as a row in the middle -- it is a legitimate
# observation, and it is the only place the model gets any information about
# high-engagement videos. Trimming it would shrink the trained range, make the
# app's extrapolation warning fire more often, and remove signal without
# removing any error. Nothing here is outside a physically plausible range
# either: no negative counts, no zero-view rows.
impossible = {
    col: int((df[col] < 0).sum())
    for col in OUTLIER_COLUMNS
    if (df[col] < 0).any()
}
print(f"Columns with physically impossible (negative) values: {impossible or 'none'}")
print("Outliers are reported, not removed -- see README for the reasoning.")

# ------------------------------------------------------- 3. Preprocessing
print("\n--- Preprocessing ---")
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}")

X = df.drop(columns=DROP_COLUMNS + [TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}  Test: {X_test.shape}")

# Impute first, engineer second. engagement_rate is derived from likes,
# comments and views -- all three of which have missing values -- so building
# it on raw columns would propagate NaN into the engineered feature.
# add_indicator keeps "this row was imputed" as a usable signal.
impute = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median', add_indicator=True), IMPUTE_NUMERIC),
    ],
    remainder='passthrough',
    verbose_feature_names_out=False,
).set_output(transform='pandas')

encode = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), make_column_selector(dtype_include=np.number)),
        ('cat', OneHotEncoder(handle_unknown='ignore'),
         make_column_selector(dtype_exclude=np.number)),
    ],
    verbose_feature_names_out=False,
)


def build_pipeline(estimator):
    return Pipeline([
        ('impute', impute),
        ('engineer', FunctionTransformer(add_engagement_rate)),
        ('encode', encode),
        ('model', estimator),
    ])


# --------------------------------------------- 4. Model building + tuning
print("\n--- Model Building ---")

# (estimator, param grid, cv folds). Trees get fewer folds -- they are the
# expensive fits and the variance between folds here is tiny.
SEARCH_SPACE = {
    'Linear Regression': (LinearRegression(), {}, 5),
    'Ridge': (Ridge(), {'model__alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}, 5),
    # The grid has to reach below Lasso's default alpha=1.0 to be useful here.
    # It stops at 1e-2 because coordinate descent stops converging below that
    # on this data, and alpha -> 0 is just OLS, already covered above.
    'Lasso': (Lasso(max_iter=20000), {'model__alpha': [1e-2, 1e-1, 1.0, 10.0]}, 5),
    'Decision Tree': (
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        {'model__max_depth': [8, 16, None], 'model__min_samples_leaf': [1, 20]},
        3,
    ),
    'Random Forest': (
        RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        {'model__min_samples_leaf': [1, 5]},
        3,
    ),
}

results = {}
fitted = {}

for name, (estimator, grid, folds) in SEARCH_SPACE.items():
    print(f"\nTraining {name}...")
    pipe = build_pipeline(estimator)

    search = GridSearchCV(
        pipe,
        grid,
        cv=KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE),
        scoring='neg_root_mean_squared_error',
        # Tree estimators already parallelise internally; nesting both layers
        # oversubscribes the CPU and duplicates the frame across processes.
        n_jobs=1 if 'Tree' in name or 'Forest' in name else -1,
    )
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)

    results[name] = {
        'CV_RMSE': -search.best_score_,
        # Standard error of the CV estimate, for the one-SE rule below.
        'CV_SE': float(
            search.cv_results_['std_test_score'][search.best_index_] / np.sqrt(folds)
        ),
        'R2': r2_score(y_test, y_pred),
        'RMSE': root_mean_squared_error(y_test, y_pred),
        'MAE': mean_absolute_error(y_test, y_pred),
        'best_params': {k.replace('model__', ''): v for k, v in search.best_params_.items()},
    }
    fitted[name] = best

    r = results[name]
    print(f"{name} - CV RMSE: {r['CV_RMSE']:.4f} | "
          f"Test R2: {r['R2']:.4f}, RMSE: {r['RMSE']:.4f}, MAE: {r['MAE']:.4f}")
    if r['best_params']:
        print(f"  best params: {r['best_params']}")

# Select on cross-validated training score, never on the test set -- the test
# set has to stay untouched to remain an honest estimate.
#
# One-standard-error rule: the linear models here tie to four decimal places,
# and picking the nominal winner off a ~0.01% gap is chasing fold noise. So
# take the simplest model whose CV RMSE is within one standard error of the
# best one. Simplicity order is declared, not inferred.
COMPLEXITY_ORDER = ['Linear Regression', 'Ridge', 'Lasso', 'Decision Tree', 'Random Forest']

lowest_name = min(results, key=lambda n: results[n]['CV_RMSE'])
threshold = results[lowest_name]['CV_RMSE'] + results[lowest_name]['CV_SE']
within_one_se = [n for n in COMPLEXITY_ORDER if results[n]['CV_RMSE'] <= threshold]

best_model_name = within_one_se[0] if within_one_se else lowest_name
best_model = fitted[best_model_name]

print(f"\nLowest CV RMSE: {lowest_name} ({results[lowest_name]['CV_RMSE']:.4f})")
print(f"One-SE threshold: {threshold:.4f}")
print(f"Within one SE: {', '.join(within_one_se)}")
print(f"\nBest Model (simplest within one SE): {best_model_name}")
print(f"  Test R2: {results[best_model_name]['R2']:.4f}")

# ------------------------------- 5. Where the error actually lives
# 3 of the 4 predictive columns carry ~5% missing values, so complete rows and
# imputed rows are effectively two different prediction problems.
y_pred_best = best_model.predict(X_test)
complete_mask = X_test[IMPUTE_NUMERIC].notna().all(axis=1).to_numpy()

print("\n--- Error breakdown by row completeness ---")
breakdown = {}
for label, mask in [('complete rows', complete_mask), ('imputed rows', ~complete_mask)]:
    if mask.sum() == 0:
        continue
    breakdown[label] = {
        'n': int(mask.sum()),
        'R2': r2_score(y_test[mask], y_pred_best[mask]),
        'RMSE': root_mean_squared_error(y_test[mask], y_pred_best[mask]),
        'MAE': mean_absolute_error(y_test[mask], y_pred_best[mask]),
    }
    b = breakdown[label]
    print(f"{label:15s} n={b['n']:6d}  R2: {b['R2']:.4f}  "
          f"RMSE: {b['RMSE']:.4f}  MAE: {b['MAE']:.4f}")

# ------------------------------------------------- 6. Feature importance
feature_names = list(best_model.named_steps['encode'].get_feature_names_out())
final_estimator = best_model.named_steps['model']

if hasattr(final_estimator, 'feature_importances_'):
    importance = final_estimator.feature_importances_
    importance_label = 'Feature importance'
else:
    # Features are standardised, so coefficient magnitudes are comparable.
    importance = np.abs(final_estimator.coef_)
    importance_label = 'Absolute coefficient (standardised)'

importance_series = (
    pd.Series(importance, index=feature_names).sort_values(ascending=False)
)

print(f"\n--- {importance_label} ({best_model_name}) ---")
print(importance_series.to_string())

plt.figure(figsize=(10, 8))
top = importance_series.head(15).iloc[::-1]
plt.barh(top.index, top.values, color='#4c72b0')
plt.xlabel(importance_label)
plt.title(f'Top features - {best_model_name}')
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'feature_importance.png', dpi=110)
plt.close()
print("Saved reports/feature_importance.png")

# Predicted vs actual
sample = np.random.default_rng(RANDOM_STATE).choice(
    len(y_test), size=min(5000, len(y_test)), replace=False
)
plt.figure(figsize=(8, 8))
plt.scatter(y_test.to_numpy()[sample], y_pred_best[sample], s=6, alpha=0.3, color='#4c72b0')
lo, hi = float(y_test.min()), float(y_test.max())
plt.plot([lo, hi], [lo, hi], 'r--', linewidth=1, label='perfect prediction')
plt.xlabel('Actual ad revenue (USD)')
plt.ylabel('Predicted ad revenue (USD)')
plt.title(f'Predicted vs Actual - {best_model_name}')
plt.legend()
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'predicted_vs_actual.png', dpi=110)
plt.close()
print("Saved reports/predicted_vs_actual.png")

# ------------------------------------------------------- 7. Persist model
joblib.dump(best_model, MODEL_PATH)
print(f"\nSaved best model to {MODEL_PATH.relative_to(REPO_ROOT)}")

# The app builds its inputs from this file rather than hardcoding options, so
# the dropdowns can never drift away from what the model was trained on.
meta = {
    'best_model': best_model_name,
    'best_params': results[best_model_name]['best_params'],
    'metrics': {k: v for k, v in results[best_model_name].items() if k != 'best_params'},
    'trained_rows': int(len(X_train)),
    'categories': {col: sorted(df[col].dropna().unique().tolist()) for col in CATEGORICAL},
    'numeric_ranges': {
        col: {
            'min': float(df[col].min()),
            'max': float(df[col].max()),
            'median': float(df[col].median()),
        }
        for col in ['views', 'likes', 'comments', 'watch_time_minutes',
                    'video_length_minutes', 'subscribers']
    },
    'target_range': {'min': float(y.min()), 'max': float(y.max())},
    'top_features': importance_series.head(10).round(6).to_dict(),
}
META_PATH.write_text(json.dumps(meta, indent=2), encoding='utf-8')
print(f"Saved model metadata to {META_PATH.relative_to(REPO_ROOT)}")

# ------------------------------------------------------ 8. Results report
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    f.write("Model comparison - ad_revenue_usd\n")
    f.write(f"Dataset: {DATA_PATH.name} ({len(df):,} rows after de-duplication)\n")
    f.write(f"Split: 80/20, random_state={RANDOM_STATE}\n")
    f.write("Selection: one-standard-error rule on cross-validated RMSE -- the\n")
    f.write("simplest model within one SE of the lowest CV RMSE. The test set is\n")
    f.write("never used for selection.\n")
    f.write(f"  Lowest CV RMSE:   {lowest_name} ({results[lowest_name]['CV_RMSE']:.4f})\n")
    f.write(f"  One-SE threshold: {threshold:.4f}\n")
    f.write(f"  Within one SE:    {', '.join(within_one_se)}\n\n")

    for name, m in results.items():
        marker = "  <-- selected" if name == best_model_name else ""
        f.write(f"{name}:{marker}\n")
        f.write(f"  CV RMSE: {m['CV_RMSE']:.4f} (+/- {m['CV_SE']:.4f} SE)\n")
        f.write(f"  R2:      {m['R2']:.4f}\n")
        f.write(f"  RMSE:    {m['RMSE']:.4f}\n")
        f.write(f"  MAE:     {m['MAE']:.4f}\n")
        if m['best_params']:
            f.write(f"  params:  {m['best_params']}\n")
        f.write("\n")

    f.write(f"Error breakdown for {best_model_name}:\n")
    for label, b in breakdown.items():
        f.write(f"  {label} (n={b['n']:,}): R2 {b['R2']:.4f}, "
                f"RMSE {b['RMSE']:.4f}, MAE {b['MAE']:.4f}\n")
    f.write("\n")

    f.write(f"{importance_label} ({best_model_name}):\n")
    for feat, val in importance_series.head(12).items():
        f.write(f"  {feat:38s} {val:.6f}\n")

    f.write("\nOutlier detection (Tukey 1.5*IQR rule, reported not removed):\n")
    f.write(outlier_summary[['lower_fence', 'upper_fence', 'n_outliers', 'pct',
                             'kurtosis', 'shape']].round(3).to_string())
    f.write("\n")
    f.write(f"  Expected flag rate under a normal:  {NORMAL_FLAG_RATE:.3f}%\n")
    f.write(f"  Expected flag rate under a uniform: 0.000% "
            f"(max |z| = {UNIFORM_MAX_Z:.3f}, inside the fences)\n")

print(f"Saved results to {RESULTS_PATH.relative_to(REPO_ROOT)}")
print("\nDone.")
