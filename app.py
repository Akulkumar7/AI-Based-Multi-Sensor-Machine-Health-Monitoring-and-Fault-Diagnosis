from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

df = pd.read_csv("test.csv")

features = [
    "max",
    "min",
    "mean",
    "sd",
    "rms",
    "skewness",
    "kurtosis",
    "crest",
    "form"
]

X = df[features]
y = df["fault"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    probabilities = None

    if request.method == "POST":

        values = [
            float(request.form["max"]),
            float(request.form["min"]),
            float(request.form["mean"]),
            float(request.form["sd"]),
            float(request.form["rms"]),
            float(request.form["skewness"]),
            float(request.form["kurtosis"]),
            float(request.form["crest"]),
            float(request.form["form"])
        ]

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

        prediction = model.predict(input_data)[0]

        probabilities = sorted(
            zip(
                model.classes_,
                model.predict_proba(input_data)[0]
            ),
            key=lambda x: x[1],
            reverse=True
        )

    return render_template(
        "index.html",
        prediction=prediction,
        probabilities=probabilities
    )


if __name__ == "__main__":
    app.run(debug=True)