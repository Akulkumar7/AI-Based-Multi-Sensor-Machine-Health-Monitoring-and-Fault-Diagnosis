r"""Train an experimental model from labeled ESP32 dashboard CSV sessions.

Example: python train_hardware_condition_model.py ..\recordings\*.csv
The split holds out whole recording sessions to reduce window leakage.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

from hardware_condition_model import FEATURES, WINDOW_SAMPLES, extract_window_features
from telemetry import CSV_HEADER

REQUIRED = set(CSV_HEADER) | {'run_label', 'session_id'}


def load_windows(paths):
    windows, labels, groups = [], [], []
    skipped = defaultdict(int)
    session_labels = {}
    for path in paths:
        with Path(path).open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
                raise ValueError(f'{path}: expected hardware CSV columns plus run_label and session_id')
            sessions = defaultdict(list)
            for line, row in enumerate(reader, start=2):
                try:
                    session_id = row['session_id'].strip()
                    label = row['run_label'].strip()
                    if not session_id or not label:
                        raise ValueError
                    if row['motor_state'] not in {'OFF', 'ON', 'DONE'}:
                        raise ValueError
                    clean = {'timestamp_ms': int(row['timestamp_ms']),
                             'mpu_ok': int(row['mpu_ok']), 'ina_ok': int(row['ina_ok'])}
                    for name in ('ax_g', 'ay_g', 'az_g', 'voltage_v', 'current_ma', 'power_mw', 'rpm'):
                        clean[name] = float(row[name])
                        if not pd.notna(clean[name]) or abs(clean[name]) == float('inf'):
                            raise ValueError
                    if clean['mpu_ok'] != 1 or clean['ina_ok'] != 1:
                        skipped['sensor_not_ok'] += 1
                        continue
                    clean['motor_state'] = row['motor_state']
                    if session_id in session_labels and session_labels[session_id] != label:
                        raise ValueError(f'{path}:{line}: one session_id has multiple run labels')
                    session_labels[session_id] = label
                    sessions[session_id].append(clean)
                except ValueError as exc:
                    if str(exc).startswith(f'{path}:'):
                        raise
                    skipped['invalid_rows'] += 1
        for session_id, rows in sessions.items():
            if len(rows) < WINDOW_SAMPLES:
                skipped['short_sessions'] += 1
                continue
            times = [row['timestamp_ms'] for row in rows]
            deltas = [b - a for a, b in zip(times, times[1:])]
            if any(delta <= 0 for delta in deltas):
                raise ValueError(f'{path}: session {session_id} has non-increasing timestamps')
            if sum(delta < 10 or delta > 100 for delta in deltas) / max(1, len(deltas)) > 0.05:
                skipped['sessions_with_bad_timing'] += 1
                continue
            label = session_labels[session_id]
            for start in range(0, len(rows) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
                chunk = rows[start:start + WINDOW_SAMPLES]
                try:
                    windows.append(extract_window_features(chunk))
                    labels.append(label)
                    groups.append(session_id)
                except ValueError:
                    skipped['invalid_windows'] += 1
    if not windows:
        raise ValueError('No usable 250-sample windows found. Use labeled dashboard exports with working sensors.')
    return pd.DataFrame(windows, columns=list(FEATURES)), pd.Series(labels), pd.Series(groups), dict(skipped)


def train(paths, output_path):
    x, y, groups, skipped = load_windows(paths)
    class_sessions = {label: groups[y == label].nunique() for label in sorted(y.unique())}
    insufficient = {label: count for label, count in class_sessions.items() if count < 3}
    if len(class_sessions) < 2:
        raise ValueError('At least two operator-labeled conditions are required')
    if insufficient:
        raise ValueError(f'Need at least 3 independent recording sessions per label for a session-held-out check; current counts: {class_sessions}')

    all_classes = set(y)
    splitter = GroupShuffleSplit(n_splits=100, test_size=0.25, random_state=42)
    split = None
    for train_idx, test_idx in splitter.split(x, y, groups):
        if set(y.iloc[train_idx]) == all_classes and set(y.iloc[test_idx]) == all_classes:
            split = train_idx, test_idx
            break
    if split is None:
        raise ValueError('Could not make a session-held-out split containing every class. Capture more independent runs per label.')

    train_idx, test_idx = split
    model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2,
                                   class_weight='balanced', random_state=42)
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    prediction = model.predict(x.iloc[test_idx])
    report = classification_report(y.iloc[test_idx], prediction, output_dict=True, zero_division=0)
    metrics = {'accuracy': float(accuracy_score(y.iloc[test_idx], prediction)),
               'classification_report': report,
               'confusion_matrix': confusion_matrix(y.iloc[test_idx], prediction,
                                                    labels=model.classes_).tolist(),
               'classes': [str(label) for label in model.classes_],
               'test_sessions': sorted(set(groups.iloc[test_idx])),
               'train_sessions': sorted(set(groups.iloc[train_idx])),
               'windows': int(len(x)), 'class_sessions': class_sessions,
               'skipped': skipped, 'evaluation': 'held-out recording sessions; experimental only'}
    bundle = {'model': model, 'features': list(FEATURES), 'window_samples': WINDOW_SAMPLES,
              'metrics': metrics, 'warning': 'Operator run labels are unverified; this model is experimental.'}
    output_path = Path(output_path)
    joblib.dump(bundle, output_path)
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_files', nargs='+', help='Labeled ESP32 dashboard session CSV files')
    parser.add_argument('--output', default='hardware_condition_model.joblib')
    args = parser.parse_args(argv)
    try:
        bundle = train(args.csv_files, args.output)
    except (OSError, ValueError) as exc:
        print(f'Cannot train hardware condition model: {exc}', file=sys.stderr)
        return 2
    metrics = bundle['metrics']
    print(f"Experimental session-held-out accuracy: {metrics['accuracy']:.3f}")
    print(f"Sessions by label: {metrics['class_sessions']}")
    print(f"Confusion matrix (labels {metrics['classes']}): {metrics['confusion_matrix']}")
    print(f"Saved experimental model to {args.output}")
    print('This does not establish validated fault diagnosis; validate on additional independent hardware runs.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
