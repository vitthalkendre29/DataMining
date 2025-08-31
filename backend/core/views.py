# Django Backend Implementation
# File: backend/core/views.py

import os
import json
import csv
import pandas as pd
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from .models import Dataset, PreprocessingResult, ClassificationResult
from .algorithms.core_algorithms import (
    DataPreprocessor, DecisionTreeClassifier, KNNClassifier, NaiveBayesClassifier, LinearRegression, SimpleNeuralNetwork, RuleBasedClassifier, ModelEvaluator)
import base64
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


@csrf_exempt
@require_http_methods(["POST"])
def upload_dataset(request):
    """Upload and preview dataset"""
    try:
        if 'file' not in request.FILES:
            return JsonResponse({'error': 'No file uploaded'}, status=400)
        
        file = request.FILES['file']
        
        # Save file
        file_content = file.read().decode('utf-8')
        file_path = default_storage.save(f'datasets/{file.name}', ContentFile(file_content))
        
        # Parse CSV
        csv_reader = csv.reader(io.StringIO(file_content))
        data = list(csv_reader)
        
        if not data:
            return JsonResponse({'error': 'Empty file'}, status=400)
        
        headers = data[0]
        rows = data[1:]
        
        # Create dataset record
        dataset = Dataset.objects.create(
            name=file.name,
            file_path=file_path,
            rows_count=len(rows),
            columns_count=len(headers),
            column_names=json.dumps(headers)
        )
        
        # Return preview
        preview_rows = rows[:10]  # First 10 rows for preview
        
        return JsonResponse({
            'dataset_id': dataset.id,
            'name': dataset.name,
            'rows_count': dataset.rows_count,
            'columns_count': dataset.columns_count,
            'headers': headers,
            'preview_data': preview_rows,
            'message': 'Dataset uploaded successfully'
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["GET"])
def get_datasets(request):
    """Get list of all datasets"""
    try:
        datasets = Dataset.objects.all().order_by('-upload_date')
        dataset_list = []
        
        for dataset in datasets:
            dataset_list.append({
                'id': dataset.id,
                'name': dataset.name,
                'rows_count': dataset.rows_count,
                'columns_count': dataset.columns_count,
                'upload_date': dataset.upload_date.isoformat(),
                'headers': json.loads(dataset.column_names)
            })
        
        return JsonResponse({'datasets': dataset_list})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def preprocess_data(request):
    """Apply preprocessing operations"""
    try:
        data = json.loads(request.body)
        dataset_id = data.get('dataset_id')
        operation = data.get('operation')
        parameters = data.get('parameters', {})
        
        # Get dataset
        dataset = Dataset.objects.get(id=dataset_id)
        
        # Load data
        with default_storage.open(dataset.file_path, 'r') as file:
            csv_reader = csv.reader(file)
            rows = list(csv_reader)
            headers = rows[0]
            data_rows = rows[1:]
        
        # Convert to numeric where possible
        processed_data = []
        for row in data_rows:
            processed_row = []
            for value in row:
                try:
                    processed_row.append(float(value))
                except ValueError:
                    processed_row.append(value)
            processed_data.append(processed_row)
        
        result = {}
        
        if operation == 'statistical_description':
            column_index = parameters.get('column_index', 0)
            column_data = [row[column_index] for row in processed_data if isinstance(row[column_index], (int, float))]
            
            if column_data:
                result = DataPreprocessor.statistical_description(column_data)
            else:
                result = {'error': 'No numeric data found in selected column'}
        
        elif operation == 'correlation':
            col1_index = parameters.get('column1_index', 0)
            col2_index = parameters.get('column2_index', 1)
            
            col1_data = [row[col1_index] for row in processed_data if isinstance(row[col1_index], (int, float))]
            col2_data = [row[col2_index] for row in processed_data if isinstance(row[col2_index], (int, float))]
            
            if len(col1_data) == len(col2_data) and col1_data:
                result = DataPreprocessor.correlation_coefficient(col1_data, col2_data)
            else:
                result = {'error': 'Invalid data for correlation analysis'}
        
        elif operation == 'normalization':
            column_index = parameters.get('column_index', 0)
            norm_type = parameters.get('type', 'min_max')
            
            column_data = [row[column_index] for row in processed_data if isinstance(row[column_index], (int, float))]
            
            if column_data:
                if norm_type == 'min_max':
                    result['normalized_data'] = DataPreprocessor.normalize_min_max(column_data)
                elif norm_type == 'z_score':
                    result['normalized_data'] = DataPreprocessor.normalize_z_score(column_data)
                elif norm_type == 'decimal_scaling':
                    result['normalized_data'] = DataPreprocessor.normalize_decimal_scaling(column_data)
                
                result['original_data'] = column_data[:10]  # First 10 for comparison
                result['normalized_preview'] = result['normalized_data'][:10]
            else:
                result = {'error': 'No numeric data found in selected column'}
        
        elif operation == 'discretization':
            column_index = parameters.get('column_index', 0)
            num_bins = parameters.get('num_bins', 5)
            
            column_data = [row[column_index] for row in processed_data if isinstance(row[column_index], (int, float))]
            
            if column_data:
                result['discretized_data'] = DataPreprocessor.discretize_equal_width(column_data, num_bins)
                result['original_data'] = column_data[:10]
                result['discretized_preview'] = result['discretized_data'][:10]
            else:
                result = {'error': 'No numeric data found in selected column'}
        
        elif operation == 'data_cleaning':
            column_index = parameters.get('column_index', 0)
            method = parameters.get('method', 'mean')
            
            column_data = [row[column_index] for row in processed_data]
            result['cleaned_data'] = DataPreprocessor.clean_data(column_data, method)
            result['original_data'] = column_data[:10]
            result['cleaned_preview'] = result['cleaned_data'][:10]
        
        elif operation == 'chi_square':
            observed = parameters.get('observed', [])
            expected = parameters.get('expected', [])
            
            if observed and expected and len(observed) == len(expected):
                result = DataPreprocessor.chi_square_test(observed, expected)
            else:
                result = {'error': 'Invalid data for chi-square test'}
        
        # Save preprocessing result
        PreprocessingResult.objects.create(
            dataset=dataset,
            operation_type=operation,
            parameters=json.dumps(parameters),
            result_data=json.dumps(result)
        )
        
        return JsonResponse({
            'operation': operation,
            'result': result,
            'message': 'Preprocessing completed successfully'
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def classify_data(request):
    """Apply classification algorithms"""
    try:
        data = json.loads(request.body)
        dataset_id = data.get('dataset_id')
        classifier_type = data.get('classifier_type')
        parameters = data.get('parameters', {})
        target_column = data.get('target_column')
        feature_columns = data.get('feature_columns', [])
        
        # Get dataset
        dataset = Dataset.objects.get(id=dataset_id)
        
        # Load data
        with default_storage.open(dataset.file_path, 'r') as file:
            csv_reader = csv.reader(file)
            rows = list(csv_reader)
            headers = rows[0]
            data_rows = rows[1:]
        
        # Prepare features and targets
        X = []
        y = []
        
        for row in data_rows:
            try:
                # Extract features
                features = [float(row[i]) for i in feature_columns]
                target = row[target_column]
                
                # Convert target to numeric if possible
                try:
                    target = float(target)
                except ValueError:
                    # Keep as string for classification
                    pass
                
                X.append(features)
                y.append(target)
            except (ValueError, IndexError):
                continue
        
        if not X or not y:
            return JsonResponse({'error': 'No valid data for classification'}, status=400)
        
        # Split data (80% train, 20% test)
        split_index = int(0.8 * len(X))
        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]
        
        # Initialize classifier
        classifier = None
        
        if classifier_type == 'decision_tree':
            criterion = parameters.get('criterion', 'entropy')
            max_depth = parameters.get('max_depth')
            classifier = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth)
        
        elif classifier_type == 'knn':
            k = parameters.get('k', 3)
            distance_metric = parameters.get('distance_metric', 'euclidean')
            classifier = KNNClassifier(k=k, distance_metric=distance_metric)
        
        elif classifier_type == 'naive_bayes':
            classifier = NaiveBayesClassifier()
        
        elif classifier_type == 'linear_regression':
            learning_rate = parameters.get('learning_rate', 0.01)
            max_iterations = parameters.get('max_iterations', 1000)
            classifier = LinearRegression(learning_rate=learning_rate, max_iterations=max_iterations)
        
        elif classifier_type == 'neural_network':
            hidden_size = parameters.get('hidden_size', 10)
            learning_rate = parameters.get('learning_rate', 0.1)
            epochs = parameters.get('epochs', 1000)
            
            input_size = len(X[0])
            output_size = len(set(y)) if isinstance(y[0], str) else 1
            
            classifier = SimpleNeuralNetwork(input_size, hidden_size, output_size, learning_rate)
            
            # Convert string labels to numeric for neural network
            if isinstance(y[0], str):
                unique_labels = list(set(y))
                y_train_numeric = [unique_labels.index(label) for label in y_train]
                y_test_numeric = [unique_labels.index(label) for label in y_test]
            else:
                y_train_numeric = y_train
                y_test_numeric = y_test
            
            classifier.fit(X_train, y_train_numeric, epochs=epochs)
            y_pred = classifier.predict(X_test)
            
            # Convert back to original labels if needed
            if isinstance(y[0], str):
                y_pred = [unique_labels[pred] for pred in y_pred]
                y_test = y_test_numeric
                y_test = [unique_labels[label] for label in y_test]
        
        elif classifier_type == 'rule_based':
            classifier = RuleBasedClassifier()
        
        else:
            return JsonResponse({'error': 'Unknown classifier type'}, status=400)
        
        # Train and predict (except for neural network which is handled above)
        if classifier_type != 'neural_network':
            classifier.fit(X_train, y_train)
            y_pred = classifier.predict(X_test)
        
        # Calculate metrics
        accuracy = ModelEvaluator.accuracy(y_test, y_pred)
        confusion_matrix = ModelEvaluator.confusion_matrix(y_test, y_pred)
        
        try:
            precision, recall, f1 = ModelEvaluator.precision_recall_f1(y_test, y_pred)
        except:
            precision = recall = f1 = 0
        
        # Save classification result
        ClassificationResult.objects.create(
            dataset=dataset,
            classifier_type=classifier_type,
            parameters=json.dumps(parameters),
            accuracy=accuracy,
            confusion_matrix=json.dumps(confusion_matrix)
        )
        
        return JsonResponse({
            'classifier_type': classifier_type,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': confusion_matrix,
            'predictions_sample': y_pred[:10],  # First 10 predictions
            'actual_sample': y_test[:10],  # First 10 actual values
            'message': 'Classification completed successfully'
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def visualize_data(request):
    """Generate data visualizations"""
    try:
        data = json.loads(request.body)
        dataset_id = data.get('dataset_id')
        chart_type = data.get('chart_type')
        parameters = data.get('parameters', {})
        
        # Get dataset
        dataset = Dataset.objects.get(id=dataset_id)
        
        # Load data
        with default_storage.open(dataset.file_path, 'r') as file:
            csv_reader = csv.reader(file)
            rows = list(csv_reader)
            headers = rows[0]
            data_rows = rows[1:]
        
        # Convert to numeric where possible
        processed_data = []
        for row in data_rows:
            processed_row = []
            for value in row:
                try:
                    processed_row.append(float(value))
                except ValueError:
                    processed_row.append(value)
            processed_data.append(processed_row)
        
        plt.figure(figsize=(10, 6))
        
        if chart_type == 'histogram':
            column_index = parameters.get('column_index', 0)
            bins = parameters.get('bins', 20)
            
            column_data = [row[column_index] for row in processed_data if isinstance(row[column_index], (int, float))]
            
            if column_data:
                plt.hist(column_data, bins=bins, alpha=0.7, edgecolor='black')
                plt.title(f'Histogram of {headers[column_index]}')
                plt.xlabel(headers[column_index])
                plt.ylabel('Frequency')
            else:
                return JsonResponse({'error': 'No numeric data for histogram'}, status=400)
        
        elif chart_type == 'scatter':
            x_column = parameters.get('x_column', 0)
            y_column = parameters.get('y_column', 1)
            
            x_data = [row[x_column] for row in processed_data if isinstance(row[x_column], (int, float))]
            y_data = [row[y_column] for row in processed_data if isinstance(row[y_column], (int, float))]
            
            if len(x_data) == len(y_data) and x_data:
                plt.scatter(x_data, y_data, alpha=0.6)
                plt.title(f'Scatter Plot: {headers[x_column]} vs {headers[y_column]}')
                plt.xlabel(headers[x_column])
                plt.ylabel(headers[y_column])
            else:
                return JsonResponse({'error': 'Invalid data for scatter plot'}, status=400)
        
        elif chart_type == 'box_plot':
            column_indices = parameters.get('column_indices', [0])
            
            plot_data = []
            labels = []
            
            for col_idx in column_indices:
                column_data = [row[col_idx] for row in processed_data if isinstance(row[col_idx], (int, float))]
                if column_data:
                    plot_data.append(column_data)
                    labels.append(headers[col_idx])
            
            if plot_data:
                plt.boxplot(plot_data, labels=labels)
                plt.title('Box Plot')
                plt.xticks(rotation=45)
            else:
                return JsonResponse({'error': 'No numeric data for box plot'}, status=400)
        
        elif chart_type == 'bar_chart':
            column_index = parameters.get('column_index', 0)
            
            # Count occurrences
            value_counts = {}
            for row in processed_data:
                value = row[column_index]
                value_counts[value] = value_counts.get(value, 0) + 1
            
            if value_counts:
                values = list(value_counts.keys())
                counts = list(value_counts.values())
                
                plt.bar(range(len(values)), counts)
                plt.title(f'Bar Chart of {headers[column_index]}')
                plt.xlabel(headers[column_index])
                plt.ylabel('Count')
                plt.xticks(range(len(values)), values, rotation=45)
            else:
                return JsonResponse({'error': 'No data for bar chart'}, status=400)
        
        elif chart_type == 'line_plot':
            x_column = parameters.get('x_column', 0)
            y_column = parameters.get('y_column', 1)
            
            x_data = [row[x_column] for row in processed_data if isinstance(row[x_column], (int, float))]
            y_data = [row[y_column] for row in processed_data if isinstance(row[y_column], (int, float))]
            
            if len(x_data) == len(y_data) and x_data:
                # Sort by x values for better line plot
                combined = list(zip(x_data, y_data))
                combined.sort(key=lambda x: x[0])
                x_sorted, y_sorted = zip(*combined)
                
                plt.plot(x_sorted, y_sorted, marker='o')
                plt.title(f'Line Plot: {headers[x_column]} vs {headers[y_column]}')
                plt.xlabel(headers[x_column])
                plt.ylabel(headers[y_column])
            else:
                return JsonResponse({'error': 'Invalid data for line plot'}, status=400)
        
        else:
            return JsonResponse({'error': 'Unknown chart type'}, status=400)
        
        plt.tight_layout()
        
        # Save plot to base64 string
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return JsonResponse({
            'chart_type': chart_type,
            'image_data': f'data:image/png;base64,{image_base64}',
            'message': 'Visualization generated successfully'
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["GET"])
def get_preprocessing_history(request):
    """Get preprocessing history for a dataset"""
    try:
        dataset_id = request.GET.get('dataset_id')
        
        if not dataset_id:
            return JsonResponse({'error': 'Dataset ID required'}, status=400)
        
        results = PreprocessingResult.objects.filter(dataset_id=dataset_id).order_by('-created_at')
        
        history = []
        for result in results:
            history.append({
                'id': result.id,
                'operation_type': result.operation_type,
                'parameters': json.loads(result.parameters),
                'result_data': json.loads(result.result_data),
                'created_at': result.created_at.isoformat()
            })
        
        return JsonResponse({'history': history})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@csrf_exempt
@require_http_methods(["GET"])
def get_classification_history(request):
    """Get classification history for a dataset"""
    try:
        dataset_id = request.GET.get('dataset_id')
        
        if not dataset_id:
            return JsonResponse({'error': 'Dataset ID required'}, status=400)
        
        results = ClassificationResult.objects.filter(dataset_id=dataset_id).order_by('-created_at')
        
        history = []
        for result in results:
            history.append({
                'id': result.id,
                'classifier_type': result.classifier_type,
                'parameters': json.loads(result.parameters),
                'accuracy': result.accuracy,
                'confusion_matrix': json.loads(result.confusion_matrix),
                'created_at': result.created_at.isoformat()
            })
        
        return JsonResponse({'history': history})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


# URL Configuration
# File: backend/core/urls.py

from django.urls import path
from . import views

urlpatterns = [
    path('upload/', views.upload_dataset, name='upload_dataset'),
    path('datasets/', views.get_datasets, name='get_datasets'),
    path('preprocess/', views.preprocess_data, name='preprocess_data'),
    path('classify/', views.classify_data, name='classify_data'),
    path('visualize/', views.visualize_data, name='visualize_data'),
    path('preprocessing-history/', views.get_preprocessing_history, name='get_preprocessing_history'),
    path('classification-history/', views.get_classification_history, name='get_classification_history'),
]


# Main URL Configuration
# File: backend/datamining_project/urls.py

from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('core.urls')),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)


# Settings Configuration
# File: backend/datamining_project/settings.py

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'your-secret-key-here'

DEBUG = True

ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'rest_framework',
    'corsheaders',
    'core',
]

MIDDLEWARE = [
    'corsheaders.middleware.CorsMiddleware',
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'datamining_project.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'datamining_project.wsgi.application'

# Database
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.mysql',
        'NAME': 'datamining_db',
        'USER': 'root',
        'PASSWORD': 'your_password',
        'HOST': 'localhost',
        'PORT': '3306',
        'OPTIONS': {
            'init_command': "SET sql_mode='STRICT_TRANS_TABLES'",
        },
    }
}

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

# Internationalization
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript, Images)
STATIC_URL = '/static/'
STATICFILES_DIRS = [BASE_DIR / 'static']
STATIC_ROOT = BASE_DIR / 'staticfiles'

# Media files
MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

# Default primary key field type
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# CORS settings
CORS_ALLOW_ALL_ORIGINS = True
CORS_ALLOWED_ORIGINS = [
    "http://localhost:4200",
    "http://127.0.0.1:4200",
]

# REST Framework settings
REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': [
        'rest_framework.renderers.JSONRenderer',
    ],
    'DEFAULT_PARSER_CLASSES': [
        'rest_framework.parsers.JSONParser',
        'rest_framework.parsers.MultiPartParser',
    ],
}

# File upload settings
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024  # 10 MB
DATA_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024  # 10 MB