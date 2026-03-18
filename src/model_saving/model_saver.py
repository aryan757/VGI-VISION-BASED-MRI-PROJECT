"""
Model Saving Module
Handles saving the keras .h5 models
"""

import os

class ModelSaver:
    """Saves trained Keras models to disk."""
    
    def __init__(self, model_dir):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

    def save_model(self, model, filename):
        save_path = os.path.join(self.model_dir, filename)
        model.save(save_path)
        print(f"Model saved to {save_path}")
        return save_path