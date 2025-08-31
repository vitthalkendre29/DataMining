from django.db import models
import json

class Dataset(models.Model):
    name = models.CharField(max_length=255)
    file_path = models.CharField(max_length=500)
    upload_date = models.DateTimeField(auto_now_add=True)
    rows_count = models.IntegerField(default=0)
    columns_count = models.IntegerField(default=0)
    column_names = models.TextField()  # JSON string
    
    def __str__(self):
        return self.name

class PreprocessingResult(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE)
    operation_type = models.CharField(max_length=100)
    parameters = models.TextField()  # JSON string
    result_data = models.TextField()  # JSON string
    created_at = models.DateTimeField(auto_now_add=True)

class ClassificationResult(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE)
    classifier_type = models.CharField(max_length=100)
    parameters = models.TextField()  # JSON string
    accuracy = models.FloatField()
    confusion_matrix = models.TextField()  # JSON string
    created_at = models.DateTimeField(auto_now_add=True)