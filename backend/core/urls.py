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