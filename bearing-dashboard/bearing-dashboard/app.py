"""Manual CWRU feature classification; no hardware or lifetime estimation."""
import logging
import math
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

FEATURES = ('max', 'min', 'mean', 'sd', 'rms', 'skewness', 'kurtosis', 'crest', 'form')
FEATURE_TITLES = ('Maximum', 'Minimum', 'Mean', 'Standard deviation', 'RMS',
                  'Skewness', 'Kurtosis', 'Crest factor', 'Form factor')
# Add entries only with project-provided authoritative documentation and a source.
VERIFIED_LABELS = {}  # label: {"name": ..., "source": ...}


def label_info(label):
    entry = VERIFIED_LABELS.get(label)
    return {'label': label, 'name': entry['name'] if entry else label,
            'verified': bool(entry)}


def train_model(path):
    data = pd.read_csv(path)
    missing = set((*FEATURES, 'fault')) - set(data.columns)
    if missing:
        raise ValueError(f'Missing dataset columns: {sorted(missing)}')
    if data.empty:
        raise ValueError('Dataset is empty')
    labels = data['fault']
    if labels.isna().any() or not labels.map(lambda x: isinstance(x, str) and bool(x.strip()) and x == x.strip()).all():
        raise ValueError('Fault labels must be nonempty, unpadded strings')
    if labels.nunique() < 2:
        raise ValueError('At least two fault classes are required')
    inputs = data.loc[:, list(FEATURES)].apply(pd.to_numeric, errors='raise')
    if not inputs.map(lambda x: math.isfinite(float(x))).all().all():
        raise ValueError('Dataset features must all be finite numeric values')
    bounds = {name: (float(inputs[name].min()), float(inputs[name].max())) for name in FEATURES}
    x_train, _, y_train, _ = train_test_split(
        inputs, labels, test_size=0.20, random_state=42, stratify=labels)
    model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    model.fit(x_train, y_train)
    return model, bounds


def validate_features(values, bounds):
    """Shared entry point for manual input and future feature sources."""
    errors, ordered = {}, []
    for name in FEATURES:
        raw = values.get(name, '')
        try:
            if raw is None or str(raw).strip() == '':
                raise ValueError('Enter a value.')
            try:
                number = float(raw)
            except (ValueError, TypeError, OverflowError):
                raise ValueError('Enter a numeric value.') from None
            if not math.isfinite(number):
                raise ValueError('Enter a finite numeric value; NaN and infinity are not allowed.')
            low, high = bounds[name]
            if not low <= number <= high:
                raise ValueError(f'Enter a value within dataset coverage: {low:.12g} to {high:.12g}.')
            ordered.append(number)
        except ValueError as exc:
            errors[name] = str(exc)
    return (None if errors else pd.DataFrame([ordered], columns=list(FEATURES))), errors


def predict_features(model, values, bounds):
    frame, errors = validate_features(values, bounds)
    if errors:
        return None, errors
    predicted = str(model.predict(frame)[0])
    scores = model.predict_proba(frame)[0]
    ranked = sorted([dict(label_info(str(label)), probability=float(score))
                     for label, score in zip(model.classes_, scores)],
                    key=lambda row: row['probability'], reverse=True)
    result = dict(label_info(predicted))
    result['probability'] = next(row['probability'] for row in ranked if row['label'] == predicted)
    result['ranked'] = ranked
    return result, {}


def create_app(data_path=None):
    app = Flask(__name__)
    model, bounds, startup_error = None, {}, None
    try:
        model, bounds = train_model(data_path or Path(__file__).with_name('test.csv'))
    except Exception:
        app.logger.exception('Could not load dataset or train Random Forest')
        startup_error = 'Analysis is unavailable because the dataset or model could not be loaded. Check the server logs and dataset, then restart the app.'

    @app.route('/', methods=['GET', 'POST'])
    def index():
        values = {name: request.form.get(name, '') for name in FEATURES}
        errors, result, message = {}, None, startup_error
        status = 503 if startup_error else 200
        if request.method == 'POST' and model is not None:
            try:
                result, errors = predict_features(model, values, bounds)
                if errors:
                    status = 400
            except Exception:
                app.logger.exception('Feature prediction failed')
                message = 'Analysis could not be completed. Please try again or contact the maintainer.'
                status = 503
        fields = [dict(name=name, title=title, bounds=bounds.get(name))
                  for name, title in zip(FEATURES, FEATURE_TITLES)]
        return render_template('index.html', fields=fields, values=values,
                               errors=errors, result=result, message=message), status
    return app


app = create_app()
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    app.run(debug=False)