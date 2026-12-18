from django.test import TestCase
from django.urls import reverse

from .model_loader import load_model_bundle


class PredictorShowcaseTests(TestCase):
    def test_home_page_loads_model_and_shows_default_prediction(self):
        response = self.client.get(reverse('predictor:home'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Django Running')
        self.assertContains(response, 'Joblib Model Loaded')
        self.assertContains(response, 'clearsky_model.joblib')
        self.assertContains(response, 'Random Forest')
        self.assertIsNotNone(response.context['prediction'])
        self.assertEqual(
            response.context['prediction']['predicted_label'],
            'Good/Moderate',
        )

    def test_home_page_post_custom_high_pm25_prediction(self):
        payload = {
            'pm2_5_mean': '78.5',
            'pm10_mean': '112.0',
            'nitrogen_dioxide_mean': '18.0',
            'sulphur_dioxide_mean': '9.5',
            'carbon_monoxide_mean': '820.0',
            'ozone_mean': '95.0',
            'pm25_lag_1d': '72.0',
            'pm25_lag_3d': '66.5',
            'pm25_lag_7d': '61.0',
            'tmr_temperature_2m_mean': '20.5',
            'tmr_relative_humidity_2m_mean': '62.0',
            'tmr_rain_sum': '0.0',
            'tmr_wind_speed_10m_mean': '5.5',
            'tmr_wind_sin': '0.25',
            'tmr_wind_cos': '0.85',
            'tmr_month': '12',
            'tmr_day_of_week': '2',
            'tmr_is_bd_weekend': '0',
        }
        response = self.client.post(reverse('predictor:home'), data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.context['is_custom_prediction'])
        self.assertIsNotNone(response.context['prediction'])
        self.assertEqual(
            response.context['prediction']['predicted_label'],
            'Unhealthy+',
        )

    def test_home_page_invalid_numeric_input_shows_error(self):
        bundle = load_model_bundle()
        payload = {col: '1.0' for col in bundle['feature_cols']}
        payload['pm2_5_mean'] = 'not-a-number'

        response = self.client.post(reverse('predictor:home'), data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIsNotNone(response.context['form_error'])
        self.assertIsNone(response.context['prediction'])

    def test_health_endpoint_returns_model_status(self):
        response = self.client.get(reverse('predictor:health'))
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['status'], 'ok')
        self.assertTrue(data['django_running'])
        self.assertTrue(data['model_loaded'])
        self.assertEqual(data['model_version'], 'clearsky-v1.0')
        self.assertEqual(data['feature_count'], 18)
