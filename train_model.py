import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATASET = "test.csv"
MODEL_FILE = "bearing_fault_model.joblib"

FEATURES = [
    "max", "min", "mean", "std", "rms",
    "skewness", "kurtosis", "crest_factor", "form_factor"
]

TARGET = "fault"

# Load dataset
df = pd.read_csv(DATASET)

required_columns = FEATURES + [TARGET]

missing = [col for col in required_columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

df = df[required_columns].dropna()

X = df[FEATURES]
y = df[TARGET]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
joblib.dump(model, MODEL_FILE)

print("\nModel saved as:", MODEL_FILE)
print("\nFault classes:", model.classes_)