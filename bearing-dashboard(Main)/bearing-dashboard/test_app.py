import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import app as dashboard
from telemetry import CSV_HEADER, TelemetryBuffer, parse_row
from hardware_condition_model import WINDOW_SAMPLES, extract_window_features
from train_hardware_condition_model import load_windows, train


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.bounds = dashboard.train_model(Path(__file__).with_name('test.csv'))
        cls.values = pd.read_csv(Path(__file__).with_name('test.csv')).iloc[0].to_dict()

    def test_feature_order_and_probabilities(self):
        frame, errors = dashboard.validate_features(dict(reversed(list(self.values.items()))), self.bounds)
        self.assertFalse(errors)
        self.assertEqual(list(frame.columns), list(dashboard.FEATURES))
        result, errors = dashboard.predict_features(self.model, self.values, self.bounds)
        self.assertEqual({r['label'] for r in result['ranked']}, set(self.model.classes_))
        self.assertAlmostEqual(sum(r['probability'] for r in result['ranked']), 1)
        expected = dict(zip(self.model.classes_, self.model.predict_proba(frame)[0]))
        for row in result['ranked']:
            self.assertEqual(row['probability'], expected[row['label']])
        self.assertEqual(result['ranked'], sorted(result['ranked'], key=lambda r: -r['probability']))

    def test_invalid_inputs_never_predict(self):
        for field in dashboard.FEATURES:
            for bad in ('', 'abc', 'NaN', 'inf', '-inf', '1e999', None, str(self.bounds[field][1] + 1)):
                values = dict(self.values, **{field: bad})
                with patch.object(self.model, 'predict') as predict:
                    result, errors = dashboard.predict_features(self.model, values, self.bounds)
                    self.assertIsNone(result)
                    self.assertIn(field, errors)
                    predict.assert_not_called()
            values = dict(self.values)
            del values[field]
            self.assertIn(field, dashboard.validate_features(values, self.bounds)[1])

    def test_routes_preserve_values_and_render_all_classes(self):
        client = dashboard.app.test_client()
        self.assertEqual(client.get('/').status_code, 200)
        response = client.post('/', data=self.values)
        self.assertEqual(response.status_code, 200)
        for label in self.model.classes_:
            self.assertIn(label.encode(), response.data)
        bad = dict(self.values, max='<invalid>')
        response = client.post('/', data=bad)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'&lt;invalid&gt;', response.data)
        self.assertIn(b'aria-invalid="true"', response.data)
        with patch('app.predict_features', side_effect=RuntimeError('private failure')):
            response = client.post('/', data=self.values)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn(b'private failure', response.data)
        self.assertFalse(dashboard.app.debug)

    def test_dataset_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'data.csv'
            self.assertEqual(dashboard.create_app(path).test_client().get('/').status_code, 503)
            original = pd.read_csv(Path(__file__).with_name('test.csv'))
            invalid_sets = [original.iloc[:0], original.drop(columns=['max']),
                            original.assign(fault=''), original.assign(max=float('inf')),
                            original.assign(fault='one-class')]
            for data in invalid_sets:
                data.to_csv(path, index=False)
                response = dashboard.create_app(path).test_client().get('/')
                self.assertEqual(response.status_code, 503)
                self.assertNotIn(b'Traceback', response.data)
            original.to_csv(path, index=False)
            with patch('app.RandomForestClassifier.fit', side_effect=RuntimeError('training failure')):
                self.assertEqual(dashboard.create_app(path).test_client().get('/').status_code, 503)

    def test_live_csv_validation_buffer_and_endpoint(self):
        good = '100,ON,1,1,0.1,0.2,0.9,4.8,138.5,669.1,156'
        self.assertAlmostEqual(parse_row(good)['vibration_g'], (0.1 ** 2 + 0.2 ** 2 + 0.9 ** 2) ** 0.5)
        buffer = TelemetryBuffer(capacity=2)
        self.assertFalse(buffer.add_line(','.join(CSV_HEADER)))
        self.assertTrue(buffer.add_line(good))
        self.assertFalse(buffer.add_line('101,ON,1,1,NaN,0,1,4,10,20,100'))
        self.assertFalse(buffer.add_line('102,ON,2,1,0,0,1,4,10,20,100'))
        self.assertFalse(buffer.add_line('103,ON,1,1,0,0,1,4,10,20,100,extra'))
        self.assertTrue(buffer.add_line('104,DONE,1,1,0,0,1,4.7,0,0,0'))
        self.assertEqual(buffer.snapshot()['status']['invalid_rows'], 3)
        self.assertEqual(len(buffer.snapshot()['samples']), 2)
        with patch.dict('os.environ', {'SERIAL_PORT': ''}):
            client = dashboard.create_app().test_client()
        response = client.get('/api/live')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['samples'], [])
        self.assertEqual(response.get_json()['condition_model']['state'], 'not_trained')
        page = client.get('/')
        self.assertIn(b'ESP32 hardware monitor', page.data)
        self.assertIn(b'Classification result', page.data)

    def test_recording_routes_and_csv_download(self):
        client = dashboard.app.test_client()
        buffer = dashboard.app.config['TELEMETRY_BUFFER']
        buffer.stop_recording()
        buffer.clear_recording()
        buffer.add_line(','.join(CSV_HEADER))
        self.assertEqual(client.post('/api/recording/start', json={'run_label': 'Bad label!'}).status_code, 400)
        self.assertEqual(client.post('/api/recording/start', json={'run_label': 'baseline_running'}).status_code, 200)
        self.assertEqual(client.get('/api/recording.csv').status_code, 409)
        self.assertTrue(buffer.add_line('200,ON,1,1,0.1,0.2,0.9,4.8,138.5,669.1,156'))
        self.assertEqual(client.post('/api/recording/stop').status_code, 200)
        download = client.get('/api/recording.csv')
        self.assertEqual(download.status_code, 200)
        self.assertTrue(download.headers['Content-Disposition'].startswith('attachment;'))
        lines = download.data.decode().splitlines()
        self.assertEqual(lines[0].split(','), [*CSV_HEADER, 'run_label', 'session_id'])
        values = lines[1].split(',')
        self.assertEqual(values[:len(CSV_HEADER)], ['200', 'ON', '1', '1', '0.1', '0.2', '0.9', '4.8', '138.5', '669.1', '156.0'])
        self.assertEqual(values[len(CSV_HEADER)], 'baseline_running')
        self.assertEqual(len(values[len(CSV_HEADER) + 1]), 32)
        self.assertEqual(client.post('/api/recording/start', json={'run_label': 'another_run'}).status_code, 409)
        self.assertEqual(client.post('/api/recording/clear').status_code, 200)
        self.assertEqual(client.post('/api/recording/start', json={'run_label': 'second_run'}).status_code, 200)
        self.assertEqual(client.post('/api/recording/clear').status_code, 409)
        client.post('/api/recording/stop')
        client.post('/api/recording/clear')

    def test_hardware_features_remove_static_gravity(self):
        rows = [dict(ax_g=0.1, ay_g=-0.2, az_g=0.97, current_ma=100,
                     voltage_v=4.9, rpm=180) for _ in range(WINDOW_SAMPLES)]
        features = extract_window_features(rows)
        self.assertAlmostEqual(features['vibration_rms_g'], 0.0)
        self.assertAlmostEqual(features['vibration_peak_g'], 0.0)
        self.assertEqual(features['current_mean_ma'], 100)
        self.assertEqual(features['rpm_mean'], 180)

    def test_hardware_trainer_requires_labeled_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'unlabeled.csv'
            path.write_text(','.join(CSV_HEADER) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'run_label and session_id'):
                load_windows([path])

    def test_hardware_training_holds_out_whole_sessions(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for label, current in (('condition_a', 80), ('condition_b', 180)):
                for run in range(3):
                    path = Path(temp) / f'{label}_{run}.csv'
                    paths.append(path)
                    with path.open('w', newline='', encoding='utf-8') as stream:
                        writer = csv.writer(stream)
                        writer.writerow([*CSV_HEADER, 'run_label', 'session_id'])
                        for sample in range(WINDOW_SAMPLES):
                            writer.writerow([sample * 20, 'ON', 1, 1, 0.1, 0.2, 0.97,
                                             4.8, current, current * 4.8, 180,
                                             label, f'{label}_{run}'])
            artifact = Path(temp) / 'condition_model.joblib'
            bundle = train(paths, artifact)
            train_sessions = set(bundle['metrics']['train_sessions'])
            test_sessions = set(bundle['metrics']['test_sessions'])
            self.assertTrue(artifact.exists())
            self.assertTrue(train_sessions.isdisjoint(test_sessions))
            self.assertEqual(set(bundle['metrics']['classes']), {'condition_a', 'condition_b'})

            test_app = dashboard.create_app()
            test_app.config['HARDWARE_CONDITION_MODEL'] = bundle
            buffer = test_app.config['TELEMETRY_BUFFER']
            buffer.add_line(','.join(CSV_HEADER))
            for sample in range(WINDOW_SAMPLES):
                row = f'{sample * 20},ON,1,1,0.1,0.2,0.97,4.8,80,384,180'
                self.assertTrue(buffer.add_line(row))
            prediction = test_app.test_client().get('/api/live').get_json()['condition_model']
            self.assertEqual(prediction['state'], 'experimental')
            self.assertIn(prediction['label'], {'condition_a', 'condition_b'})


if __name__ == '__main__':
    unittest.main()
