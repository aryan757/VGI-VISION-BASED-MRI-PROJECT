"""
Model Testing Module
Evaluates and tests trained image classification models
"""

import os
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report

class ModelEvaluator:
    """Evaluates and tests all trained models."""
    
    def __init__(self, model_dir):
        self.model_dir = model_dir

    def evaluate_model(self, model_filename, test_generator, model_name="Model"):
        print(f"\n--- Evaluating {model_name} ---")
        model_path = os.path.join(self.model_dir, model_filename)
        
        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}")
            return
            
        model = load_model(model_path)
        print(f"Model loaded successfully from {model_path}!")
        model.summary()

        y_pred_prob = model.predict(test_generator)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = test_generator.classes

        print(classification_report(y_true, y_pred, target_names=[f'Class {i}' for i in range(4)]))