from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from django.conf import settings

MODEL_PATH = Path(settings.BASE_DIR) / 'models' / 'clearsky_model.joblib'

FEATURE_LABELS = {
    'pm2_5_mean': 'Today PM2.5 Mean (µg/m³)',
    'pm10_mean': 'Today PM10 Mean (µg/m³)',
    'nitrogen_dioxide_mean': 'NO₂ Mean (µg/m³)',
    'sulphur_dioxide_mean': 'SO₂ Mean (µg/m³)',
    'carbon_monoxide_mean': 'CO Mean (µg/m³)',
    'ozone_mean': 'Ozone Mean (µg/m³)',
    'pm25_lag_1d': 'PM2.5 Lag 1 Day (µg/m³)',
    'pm25_lag_3d': 'PM2.5 Lag 3 Days (µg/m³)',
    'pm25_lag_7d': 'PM2.5 Lag 7 Days (µg/m³)',
    'tmr_temperature_2m_mean': 'Tomorrow Temp Mean (°C)',
    'tmr_relative_humidity_2m_mean': 'Tomorrow Humidity Mean (%)',
    'tmr_rain_sum': 'Tomorrow Rain Sum (mm)',
    'tmr_wind_speed_10m_mean': 'Tomorrow Wind Speed (km/h)',
    'tmr_wind_sin': 'Tomorrow Wind Dir (sin)',
    'tmr_wind_cos': 'Tomorrow Wind Dir (cos)',
    'tmr_month': 'Tomorrow Month (1–12)',
    'tmr_day_of_week': 'Tomorrow Day of Week (0–6)',
    'tmr_is_bd_weekend': 'Tomorrow BD Weekend (0/1)',
}


@lru_cache(maxsize=1)
def load_model_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'Model file not found at {MODEL_PATH}')
    return joblib.load(MODEL_PATH)


def get_model_summary(bundle):
    pipeline = bundle['pipeline']
    classifier = pipeline.named_steps.get('clf', pipeline)
    file_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)

    return {
        'file_name': MODEL_PATH.name,
        'file_path': str(MODEL_PATH),
        'file_size_mb': file_size_mb,
        'model_name': bundle.get('model_name', 'Unknown'),
        'model_version': bundle.get('model_version', 'Unknown'),
        'estimator_type': type(classifier).__name__,
        'pipeline_steps': list(getattr(pipeline, 'named_steps', {}).keys()),
        'class_names': bundle.get('class_names', []),
        'feature_count': len(bundle.get('feature_cols', [])),
        'epa_breakpoints': bundle.get('epa_breakpoints', ''),
        'train_period': bundle.get('train_period', ''),
        'test_period': bundle.get('test_period', ''),
        'fresh_period': bundle.get('fresh_period', ''),
        'test_vs_fresh': bundle.get('test_vs_fresh', []),
        'benchmark_table': bundle.get('benchmark_table', []),
    }


def predict_from_features(bundle, feature_values):
    feature_cols = bundle['feature_cols']
    class_names = bundle['class_names']
    pipeline = bundle['pipeline']

    row = {col: float(feature_values[col]) for col in feature_cols}
    df = pd.DataFrame([row], columns=feature_cols)

    pred_idx = int(pipeline.predict(df)[0])
    probabilities = pipeline.predict_proba(df)[0]

    class_probs = [
        {
            'index': int(cls_idx),
            'label': class_names[int(cls_idx)] if int(cls_idx) < len(class_names) else str(cls_idx),
            'probability': round(float(prob) * 100, 2),
        }
        for cls_idx, prob in zip(pipeline.classes_, probabilities)
    ]

    predicted_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
    return {
        'predicted_index': pred_idx,
        'predicted_label': predicted_label,
        'probabilities': class_probs,
    }
