import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("machine_health_dataset.csv")

features = [
    "vibration_rms_g",
    "vibration_peak_g",
    "kurtosis",
    "dominant_frequency_hz",
    "current_a",
    "temperature_c",
    "rpm"
]

X = df[features]
y = df["condition"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=2, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
).plot()

plt.title("Machine Health Fault Classification")
plt.tight_layout()
plt.show()

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

importance.sort_values().plot(kind="barh")
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()

print("\nEnter Machine Sensor Values")

vibration_rms = float(input("Vibration RMS (g): "))
vibration_peak = float(input("Vibration Peak (g): "))
kurtosis = float(input("Kurtosis: "))
frequency = float(input("Dominant Frequency (Hz): "))
current = float(input("Current (A): "))
temperature = float(input("Temperature (°C): "))
rpm = float(input("RPM: "))

input_data = pd.DataFrame([[
    vibration_rms,
    vibration_peak,
    kurtosis,
    frequency,
    current,
    temperature,
    rpm
]], columns=features)

prediction = model.predict(input_data)[0]
probabilities = model.predict_proba(input_data)[0]

print("\nPredicted Machine Condition:", prediction)

print("\nPrediction Probabilities:")

for condition, probability in zip(
    model.classes_,
    probabilities
):
    print(f"{condition}: {probability * 100:.2f}%")