"""
Data Preprocessing Module
Handles creating ImageDataGenerators for image data
"""

import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

class DataPreprocessor:
    """Sets up the ImageDataGenerators for training, validation, and testing."""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def prepare_data_generators(self):
        print("\n--- Preparing Data Generators ---")
        train_dir = os.path.join(self.data_dir, 'Training')
        test_dir = os.path.join(self.data_dir, 'Testing')

        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )

        test_datagen = ImageDataGenerator(rescale=1./255)

        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            subset='training'
        )

        val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            subset='validation'
        )

        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator