"""Manual CWRU feature classification; no hardware or lifetime estimation."""
import logging
import math
import os
import csv
import io
import re
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from hardware_condition_model import FEATURES as HARDWARE_FEATURES, WINDOW_SAMPLES, extract_window_features
from telemetry import CSV_HEADER, TelemetryBuffer, start_serial_receiver

FEATURES = ('max', 'min', 'mean', 'sd', 'rms', 'skewness', 'kurtosis', 'crest', 'form')
FEATURE_TITLES = ('Maximum', 'Minimum', 'Mean', 'Standard deviation', 'RMS',
                  'Skewness', 'Kurtosis', 'Crest factor', 'Form factor')
# These class codes in the supplied CSV use the CWRU fault-type prefixes and
# three-digit defect-size codes. Preserve the exact class label in every result
# so the readable name can be traced back to the training data.
CWRU_FAULT_SPECS = 'https://engineering.case.edu/bearingdatacenter/fault-specifications'
_CWRU_CLASS_NAMES = {
    'Normal_1': 'Normal bearing class',
    'Ball_007_1': 'Ball-element fault · 0.007 in defect',
    'Ball_014_1': 'Ball-element fault · 0.014 in defect',
    'Ball_021_1': 'Ball-element fault · 0.021 in defect',
    'IR_007_1': 'Inner-race fault · 0.007 in defect',
    'IR_014_1': 'Inner-race fault · 0.014 in defect',
    'IR_021_1': 'Inner-race fault · 0.021 in defect',
    'OR_007_6_1': 'Outer-race fault · 0.007 in defect',
    'OR_014_6_1': 'Outer-race fault · 0.014 in defect',
    'OR_021_6_1': 'Outer-race fault · 0.021 in defect',
}
VERIFIED_LABELS = {
    label: {'name': name, 'source': CWRU_FAULT_SPECS}
    for label, name in _CWRU_CLASS_NAMES.items()
}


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
    app.config['TELEMETRY_BUFFER'] = TelemetryBuffer()
    model_path = Path(__file__).with_name('hardware_condition_model.joblib')
    app.config['HARDWARE_CONDITION_MODEL'] = None
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if bundle.get('features') != list(HARDWARE_FEATURES) or bundle.get('window_samples') != WINDOW_SAMPLES:
                raise ValueError('Hardware model feature schema does not match this app')
            app.config['HARDWARE_CONDITION_MODEL'] = bundle
        except Exception:
            app.logger.exception('Could not load optional hardware condition model')
    serial_port = os.environ.get('SERIAL_PORT', '').strip()
    if serial_port:
        try:
            baud = int(os.environ.get('SERIAL_BAUD', '115200'))
            if not 300 <= baud <= 2000000:
                raise ValueError('SERIAL_BAUD must be between 300 and 2000000')
            start_serial_receiver(app.config['TELEMETRY_BUFFER'], serial_port, baud)
        except (TypeError, ValueError) as exc:
            app.config['TELEMETRY_BUFFER'].set_status(False, 'configuration_error', str(exc))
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

    @app.get('/api/live')
    def live_data():
        snapshot = app.config['TELEMETRY_BUFFER'].snapshot()
        bundle = app.config['HARDWARE_CONDITION_MODEL']
        if bundle is None:
            snapshot['condition_model'] = {
                'state': 'not_trained',
                'message': 'No experimental model is available. Train only from labeled hardware-session exports.'}
        elif len(snapshot['samples']) < WINDOW_SAMPLES:
            snapshot['condition_model'] = {
                'state': 'collecting_window',
                'message': f"Collecting a {WINDOW_SAMPLES}-sample window before experimental inference."}
        else:
            try:
                features = extract_window_features(snapshot['samples'][-WINDOW_SAMPLES:])
                frame = pd.DataFrame([[
                    features[name] for name in bundle['features']
                ]], columns=bundle['features'])
                model = bundle['model']
                predicted = str(model.predict(frame)[0])
                probabilities = model.predict_proba(frame)[0]
                probability = float(max(probabilities))
                snapshot['condition_model'] = {
                    'state': 'experimental', 'label': predicted, 'probability': probability,
                    'message': 'Experimental estimate from operator-labeled runs; not a validated fault diagnosis.'}
            except Exception:
                app.logger.exception('Live experimental model inference failed')
                snapshot['condition_model'] = {
                    'state': 'error', 'message': 'Experimental inference is unavailable; sensor monitoring continues.'}
        return jsonify(snapshot)

    @app.post('/api/recording/start')
    def start_recording():
        buffer = app.config['TELEMETRY_BUFFER']
        payload = request.get_json(silent=True) or {}
        run_label = payload.get('run_label', '')
        if not isinstance(run_label, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', run_label):
            return jsonify(error='Enter a lowercase run label using letters, numbers, underscores, or hyphens (48 characters max).'), 400
        if not buffer.start_recording(run_label):
            return jsonify(error='A recording is active or saved rows already exist. Stop, download, and clear the previous session first.'), 409
        return jsonify(recording=buffer.recording_snapshot())

    @app.post('/api/recording/stop')
    def stop_recording():
        buffer = app.config['TELEMETRY_BUFFER']
        buffer.stop_recording()
        return jsonify(recording=buffer.recording_snapshot())

    @app.post('/api/recording/clear')
    def clear_recording():
        buffer = app.config['TELEMETRY_BUFFER']
        if not buffer.clear_recording():
            return jsonify(error='Stop the active recording before clearing it.'), 409
        return jsonify(recording=buffer.recording_snapshot())

    @app.get('/api/recording.csv')
    def download_recording():
        buffer = app.config['TELEMETRY_BUFFER']
        try:
            rows, _, run_label, session_id = buffer.completed_recording_rows()
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 409
        if not rows:
            return jsonify(error='There are no recorded rows to download.'), 404
        output = io.StringIO(newline='')
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow((*CSV_HEADER, 'run_label', 'session_id'))
        for row in rows:
            writer.writerow([row[name] for name in CSV_HEADER] + [run_label, session_id])
        return Response(output.getvalue(), mimetype='text/csv; charset=utf-8',
                        headers={'Content-Disposition': 'attachment; filename=esp32_session.csv',
                                 'Cache-Control': 'no-store'})

    return app


app = create_app()
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    app.run(debug=False)
