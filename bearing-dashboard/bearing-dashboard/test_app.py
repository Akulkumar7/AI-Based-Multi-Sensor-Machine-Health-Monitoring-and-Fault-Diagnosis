import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import app as dashboard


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


if __name__ == '__main__':
    unittest.main()
