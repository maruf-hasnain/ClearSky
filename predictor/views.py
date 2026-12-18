from django.http import JsonResponse
from django.shortcuts import render

from .model_loader import (
    FEATURE_LABELS,
    get_model_summary,
    load_model_bundle,
    predict_from_features,
)


def home(request):
    context = {
        'model_loaded': False,
        'load_error': None,
        'form_error': None,
        'summary': None,
        'fields': [],
        'prediction': None,
        'is_custom_prediction': False,
    }

    try:
        bundle = load_model_bundle()
    except Exception as exc:
        context['load_error'] = str(exc)
        return render(request, 'predictor/home.html', context, status=500)

    context['model_loaded'] = True
    context['summary'] = get_model_summary(bundle)

    feature_cols = bundle['feature_cols']
    feature_medians = bundle.get('feature_medians', {})

    input_values = {}
    if request.method == 'POST':
        context['is_custom_prediction'] = True
        for col in feature_cols:
            raw = request.POST.get(col, '').strip()
            if raw == '':
                input_values[col] = feature_medians.get(col, 0.0)
            else:
                input_values[col] = raw
    else:
        for col in feature_cols:
            val = feature_medians.get(col, 0.0)
            input_values[col] = round(float(val), 4)

    context['fields'] = [
        {
            'name': col,
            'label': FEATURE_LABELS.get(col, col),
            'value': input_values[col],
            'median': round(float(feature_medians.get(col, 0.0)), 4),
        }
        for col in feature_cols
    ]

    try:
        numeric_values = {col: float(input_values[col]) for col in feature_cols}
        context['prediction'] = predict_from_features(bundle, numeric_values)
    except ValueError as exc:
        context['form_error'] = f'Please enter valid numeric values for all fields. ({exc})'
    except Exception as exc:
        context['form_error'] = f'Prediction failed: {exc}'

    return render(request, 'predictor/home.html', context)


def health(request):
    try:
        bundle = load_model_bundle()
        summary = get_model_summary(bundle)
        return JsonResponse(
            {
                'status': 'ok',
                'django_running': True,
                'model_loaded': True,
                'model_name': summary['model_name'],
                'model_version': summary['model_version'],
                'estimator_type': summary['estimator_type'],
                'feature_count': summary['feature_count'],
                'class_names': summary['class_names'],
            }
        )
    except Exception as exc:
        return JsonResponse(
            {
                'status': 'error',
                'django_running': True,
                'model_loaded': False,
                'error': str(exc),
            },
            status=500,
        )
