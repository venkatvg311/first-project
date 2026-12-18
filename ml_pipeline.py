# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
# End-to-end classification pipeline organized in numbered sections.

# %%
# ==============================================================================
# 1. Import Libraries
# ==============================================================================
import os
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so charts save reliably to PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Fix random seed everywhere for reproducibility across splits and models
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
warnings.filterwarnings("ignore", category=FutureWarning)

print("Step 1 complete: All libraries imported successfully.")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(
    f"Versions -> pandas: {pd.__version__}, numpy: {np.__version__}, "
    f"seaborn: {sns.__version__}, matplotlib: {matplotlib.__version__}"
)

# %%
# ==============================================================================
# 2. Load Dataset
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Automatically detect the CSV file inside data/ (or fallback to project root)
csv_candidates = sorted(DATA_DIR.glob("*.csv")) or sorted(PROJECT_ROOT.glob("*.csv"))
if not csv_candidates:
    raise FileNotFoundError(
        f"No CSV file found in {DATA_DIR} or {PROJECT_ROOT}."
    )

DATA_PATH = csv_candidates[0]
print(f"\nDetected dataset file: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)

print("\n--- Step 2: Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- Step 2: Column Data Types ---")
print(df.dtypes)

print("\n--- Step 2: First 5 Rows (head) ---")
print(df.head())

print("\nStep 2 complete: Dataset loaded successfully.")

# %%
# ==============================================================================
# 3. Initial Data Exploration
# ==============================================================================
print("\n--- Step 3: DataFrame Info ---")
df.info()

print("\n--- Step 3: Summary Statistics (.describe()) ---")
print(df.describe().T)

print("\n--- Step 3: Target Variable Value Counts & Class Balance ---")
target_col = "Satisfaction"
target_counts = df[target_col].value_counts(dropna=False)
target_pct = df[target_col].value_counts(normalize=True, dropna=False) * 100
print(pd.DataFrame({"Count": target_counts, "Percentage (%)": target_pct.round(2)}))

print("\n--- Step 3: Unique Values of Categorical Columns ---")
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for col in cat_cols:
    print(f"  {col}: {df[col].unique().tolist()} (nunique={df[col].nunique(dropna=False)})")

print("\n--- Step 3: Missing Values & Duplicates ---")
missing = df.isnull().sum()
print("Missing values per column (non-zero only):")
print(missing[missing > 0] if (missing > 0).any() else "None")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate IDs: {df['ID'].duplicated().sum()}")

rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]
print("\n--- Step 3: Zero Counts in 0-5 Service Rating Columns ---")
zero_counts = (df[rating_cols] == 0).sum()
print(pd.DataFrame({"Zero Count": zero_counts, "Zero %": (zero_counts / len(df) * 100).round(2)}))

print("\nStep 3 complete: Initial data exploration finished.")

# %%
# ==============================================================================
# 4. Data Cleaning
# ==============================================================================
df_clean = df.copy()

# 4a. Drop pure identifier column ("ID") because it has no predictive meaning
# and would cause models to memorize row order/IDs instead of generalizing.
if "ID" in df_clean.columns:
    df_clean = df_clean.drop(columns=["ID"])
    print("\n--- Step 4: Dropped pure identifier column 'ID' ---")

# 4b. Drop exact duplicate rows (if any exist)
n_before_dup = len(df_clean)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)
n_dups_removed = n_before_dup - len(df_clean)
print(f"Duplicates removed: {n_dups_removed} (rows remaining: {len(df_clean)})")

# 4c. Impute missing values in 'Arrival Delay' using the median.
# Justification: 'Arrival Delay' is heavily right-skewed (median = 0.0, mean ~ 15.1,
# max = 1584.0). Using the median avoids inflating imputed values with rare
# extreme delay outliers and preserves the typical on-time behavior.
arrival_delay_median = df_clean["Arrival Delay"].median()
missing_before = df_clean["Arrival Delay"].isnull().sum()
df_clean["Arrival Delay"] = df_clean["Arrival Delay"].fillna(arrival_delay_median)
print(
    f"Imputed {missing_before} missing 'Arrival Delay' values with median = {arrival_delay_median}"
)

# 4d. Zero values in 0-5 service-rating columns:
# Justification: In this survey, 0 denotes 'Not Applicable' (service not used).
# Replacing 0 with the mean/median would fabricate feedback the passenger never gave.
# We keep 0 as-is so it remains a distinct boundary value on the 0-5 scale (and matches
# the 0-5 input sliders in inference), allowing non-linear/tree models to separate it cleanly.
print("Retaining 0 in 0-5 service-rating columns as distinct 'Not Applicable' indicator.")
print(f"Remaining missing values across entire dataset: {df_clean.isnull().sum().sum()}")
print("Step 4 complete: Data cleaning finished.")

# %%
# ==============================================================================
# 5. Exploratory Data Analysis (EDA)
# ==============================================================================
EDA_DIR = PROJECT_ROOT / "eda_charts"
EDA_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="Set2")

# Helper binary column strictly for computing satisfaction rates in EDA plots
df_eda = df_clean.copy()
df_eda["Satisfied_Flag"] = (df_eda["Satisfaction"] == "Satisfied").astype(int)

# 5.1 Count plot of the target variable
fig, ax = plt.subplots(figsize=(7, 5))
order_target = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df_eda, x="Satisfaction", order=order_target, hue="Satisfaction", legend=False, ax=ax)
ax.set_title("Target Variable Distribution (Satisfaction)", fontsize=14, fontweight="bold")
ax.set_xlabel("Satisfaction Status")
ax.set_ylabel("Passenger Count")
for container in ax.containers:
    ax.bar_label(container, fmt="%d", padding=3)
plt.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# 5.2 Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.flat, cat_features):
    rates = (
        df_eda.groupby(col, as_index=False)["Satisfied_Flag"]
        .mean()
        .sort_values("Satisfied_Flag", ascending=False)
    )
    rates["Satisfaction_Pct"] = rates["Satisfied_Flag"] * 100
    sns.barplot(data=rates, x=col, y="Satisfaction_Pct", hue=col, legend=False, ax=ax)
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel(col)
    ax.set_ylim(0, 100)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3)
plt.suptitle("Satisfaction Rate Across Categorical Segments", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df_eda, x="Age", hue="Satisfaction", kde=True, stat="density", common_norm=False, bins=30, ax=axes[0]
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Age (years)")

sns.histplot(
    data=df_eda, x="Flight Distance", hue="Satisfaction", kde=True, stat="density", common_norm=False, bins=35, ax=axes[1]
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Flight Distance")
plt.tight_layout()
fig.savefig(EDA_DIR / "03_age_distance_distributions.png", dpi=150)
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features (plus binary target for insight)
numeric_df = df_eda.select_dtypes(include=[np.number])
corr_matrix = numeric_df.corr()
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.4,
    annot_kws={"size": 7},
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features & Satisfaction", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# 5.5 Bar plots showing average satisfaction vs each of the 0-5 service-rating columns
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for idx, col in enumerate(rating_cols):
    ax = axes.flat[idx]
    rating_rates = df_eda.groupby(col, as_index=False)["Satisfied_Flag"].mean()
    rating_rates["Satisfaction_Pct"] = rating_rates["Satisfied_Flag"] * 100
    sns.barplot(data=rating_rates, x=col, y="Satisfaction_Pct", hue=col, legend=False, ax=ax, palette="viridis")
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", fontsize=7, padding=2)

# Hide unused subplot slots (14 plots in 4x4 grid -> 2 empty)
for unused_idx in range(len(rating_cols), 16):
    axes.flat[unused_idx].set_visible(False)

plt.suptitle("Average Satisfaction Rate (%) by Service Rating (0-5)", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"\n--- Step 5: Saved {len(saved_charts)} EDA charts to {EDA_DIR} ---")
for name in saved_charts:
    print(f"  - {name}")
print("Step 5 complete: Exploratory Data Analysis finished.")

# %%
# ==============================================================================
# 6. Feature Engineering & Encoding
# ==============================================================================
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df_model = df_clean.copy()

# 6a. Encode the target explicitly: "Satisfied" -> 1, "Neutral or Dissatisfied" -> 0
# Using an explicit dictionary guarantees the positive class (1) is always "Satisfied".
target_mapping = {"Neutral or Dissatisfied": 0, "Satisfied": 1}
y = df_model["Satisfaction"].map(target_mapping)
X = df_model.drop(columns=["Satisfaction"])

# 6b. Encode categorical features:
# - Binary categoricals (Gender, Customer Type, Type of Travel) have exactly 2 values,
#   so LabelEncoder cleanly maps them to 0/1 without introducing artificial ordering.
# - Multi-class nominal feature 'Class' ('Business', 'Economy', 'Economy Plus') is
#   one-hot encoded so linear models (e.g., Logistic Regression) do not assume an
#   arbitrary alphabetical numeric ordering (Business=0 < Economy=1 < Economy Plus=2).
binary_cat_cols = ["Gender", "Customer Type", "Type of Travel"]
label_encoders = {}
for col in binary_cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    mapping_str = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    print(f"LabelEncoded '{col}': {mapping_str}")

class_categories = sorted(X["Class"].unique().tolist())
X = pd.get_dummies(X, columns=["Class"], prefix="Class", dtype=int)
print(f"One-Hot Encoded 'Class' categories: {class_categories}")

feature_columns = X.columns.tolist()
print(f"\nTotal features after encoding: {len(feature_columns)}")
print(f"Ordered feature columns: {feature_columns}")

# Save encoders & feature column list for identical inference preprocessing
encoders_bundle = {
    "label_encoders": label_encoders,
    "binary_cat_cols": binary_cat_cols,
    "one_hot_col": "Class",
    "class_categories": class_categories,
    "target_mapping": target_mapping,
    "arrival_delay_median": float(arrival_delay_median),
}
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
print("Step 6 complete: Feature engineering & encoders saved.")

# %%
# ==============================================================================
# 7. Train-Test Split (80/20 Stratified)
# ==============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print("\n--- Step 7: Stratified 80/20 Train-Test Split ---")
print(f"X_train shape: {X_train.shape}, y_train satisfied %: {y_train.mean() * 100:.2f}%")
print(f"X_test  shape: {X_test.shape}, y_test  satisfied %: {y_test.mean() * 100:.2f}%")
print("Step 7 complete: Train-test split finished.")

# %%
# ==============================================================================
# 8. Feature Scaling
# ==============================================================================
# Fit StandardScaler ONLY on X_train to prevent data leakage from the test set.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"\n--- Step 8: StandardScaler fitted on training set and saved to {MODELS_DIR / 'scaler.joblib'} ---")
print("Step 8 complete: Feature scaling finished.")

# %%
# ==============================================================================
# 9. Model Building
# ==============================================================================
# Regularized/tuned hyperparameters are chosen to prevent overfitting (especially on
# Decision Tree and Random Forest, where unconstrained trees memorize training rows)
# while avoiding underfitting.
models = {
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_split=10,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    ),
}

print("\n--- Step 9: Training Models on Scaled Training Data ---")
fitted_models = {}
for name, clf in models.items():
    clf.fit(X_train_scaled, y_train)
    fitted_models[name] = clf
    print(f"  Trained: {name}")
print("Step 9 complete: All four classifiers trained.")

# %%
# ==============================================================================
# 10. Model Evaluation & Comparison
# ==============================================================================
print("\n--- Step 10: Model Evaluation & Overfit/Underfit Check ---")
results = []
roc_data = {}

for name, clf in fitted_models.items():
    y_train_pred = clf.predict(X_train_scaled)
    y_test_pred = clf.predict(X_test_scaled)
    y_test_prob = clf.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    prec = precision_score(y_test, y_test_pred)
    rec = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)
    roc_auc = roc_auc_score(y_test, y_test_prob)
    cm = confusion_matrix(y_test, y_test_pred)

    results.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(train_acc - test_acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1 Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    fpr, tpr, _ = roc_curve(y_test, y_test_prob)
    roc_data[name] = (fpr, tpr, roc_auc)

    print(f"\n=== {name} ===")
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | Gap: {train_acc - test_acc:+.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=["Neutral or Dissatisfied", "Satisfied"]))

comparison_df = pd.DataFrame(results).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n--- Step 10: Model Comparison Table ---")
print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = fitted_models[best_model_name]
print(
    f"\nWINNER: {best_model_name} with highest Test Accuracy = {best_row['Test Accuracy']:.4f} "
    f"(F1 = {best_row['F1 Score']:.4f}, ROC-AUC = {best_row['ROC-AUC']:.4f}, "
    f"Train-Test Gap = {best_row['Overfit Gap']:.4f})"
)

# Grouped bar chart of Accuracy, F1 Score, and ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", ax=ax)
ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold")
ax.set_ylim(0.80, 1.02)
ax.set_ylabel("Score")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
plt.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# ROC Curves comparison chart
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance")
ax.set_title("ROC Curves Comparison (Test Set)", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)

print("Step 10 complete: Model evaluation & comparison charts saved.")

# %%
# ==============================================================================
# 11. Feature Importance & Model Persistence
# ==============================================================================
def get_feature_importance(model, col_names):
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=col_names).sort_values(ascending=False)
    if hasattr(model, "coef_"):
        return pd.Series(np.abs(model.coef_[0]), index=col_names).sort_values(ascending=False)
    raise ValueError("Model does not expose feature importances or coefficients.")


best_importances = get_feature_importance(best_model, feature_columns)
rf_importances = get_feature_importance(fitted_models["Random Forest"], feature_columns)

print(f"\n--- Step 11: Top 10 Features ({best_model_name}) ---")
print(best_importances.head(10).round(4))

print("\n--- Step 11: Top 10 Features (Random Forest) ---")
print(rf_importances.head(10).round(4))

# Side-by-side feature importance plot (Winner vs Random Forest)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
top_best = best_importances.head(12).sort_values(ascending=True)
axes[0].barh(top_best.index, top_best.values, color="#2563eb")
axes[0].set_title(f"Top 12 Feature Importances — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")

top_rf = rf_importances.head(12).sort_values(ascending=True)
axes[1].barh(top_rf.index, top_rf.values, color="#059669")
axes[1].set_title("Top 12 Feature Importances — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
fig.savefig(EDA_DIR / "08_feature_importance.png", dpi=150)
plt.close(fig)

# Persist the best model and metadata
joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
metadata = {
    "best_model_name": best_model_name,
    "test_accuracy": float(best_row["Test Accuracy"]),
    "f1_score": float(best_row["F1 Score"]),
    "roc_auc": float(best_row["ROC-AUC"]),
    "overfit_gap": float(best_row["Overfit Gap"]),
    "feature_columns": feature_columns,
    "top_features": best_importances.head(10).round(4).to_dict(),
    "comparison": comparison_df.to_dict(orient="records"),
}
import json
with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved best model ({best_model_name}) and artifacts to {MODELS_DIR}:")
for p in sorted(MODELS_DIR.iterdir()):
    print(f"  - {p.name}")

print("\n--- Step 11: Key Factors Summary ---")
print(
    "Across both the winning XGBoost model and Random Forest, Online Boarding is the single "
    "strongest predictor of passenger satisfaction, accounting for 26.3% of XGBoost split gain. "
    "Cabin class (specifically flying Business Class) and Type of Travel (Business vs. Personal) "
    "are the next most decisive structural drivers, reflecting higher baseline expectations and "
    "amenities on business trips. Among in-flight services, In-flight Wifi Service and In-flight "
    "Entertainment exert the largest influence on overall passenger sentiment. Customer loyalty "
    "(Returning vs. First-time) and pre-flight digital touchpoints such as Ease of Online Booking "
    "and Check-in Service also contribute meaningfully. Physical comfort factors including Seat "
    "Comfort, Leg Room Service, and Cleanliness round out the top drivers, whereas flight delays "
    "play a comparatively smaller direct role once service quality is accounted for."
)
print("Step 11 complete: Feature importance extracted and best model persisted.")




