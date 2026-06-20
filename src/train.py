import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

# =====================================
# Load Dataset
# =====================================
df = pd.read_csv("data/credit_data.csv")

print("Dataset Shape:", df.shape)

# =====================================
# Handle Missing Values
# =====================================
df = df.dropna()

# =====================================
# Encode Categorical Columns
# =====================================
label_encoders = {}

categorical_cols = df.select_dtypes(include=["object"]).columns

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# =====================================
# Features and Target
# =====================================
TARGET = "loan_status"

X = df.drop(columns=[TARGET])
y = df[TARGET]

# =====================================
# Train/Test Split
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# =====================================
# Random Forest Model
# =====================================
model = RandomForestClassifier(
    n_estimators=100,      # Reduced from 300 to 100
    max_depth=15,          # Limits tree size
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
model.fit(X_train, y_train)

# =====================================
# Predictions
# =====================================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# =====================================
# Evaluation
# =====================================
print("\n========== MODEL PERFORMANCE ==========")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =====================================
# Save Model
# =====================================
joblib.dump(model, "models/credit_scoring_model.pkl", compress=3)
joblib.dump(list(X.columns), "models/feature_names.pkl")

print("\n✅ Model saved to models/credit_scoring_model.pkl")
print("✅ Feature names saved to models/feature_names.pkl")