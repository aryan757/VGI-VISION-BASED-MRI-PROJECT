"""
Data Loading Module
Handles counting and exploring image data directories
"""

import os


class DataLoader:
    """Explores the image dataset directories."""
    
    def __init__(self, data_dir):
        self.data_dir = data_dir

    def explore_data(self):
        """Prints the count of images in each class for training and testing."""
        print("--- Data Exploration ---")
        testing_dir = os.path.join(self.data_dir, 'Testing')
        training_dir = os.path.join(self.data_dir, 'Training')
        
        try:
            print("Glioma test images:", len(os.listdir(os.path.join(testing_dir, 'glioma'))))
            print("Meningioma test images:", len(os.listdir(os.path.join(testing_dir, 'meningioma'))))
            print("No tumor test images:", len(os.listdir(os.path.join(testing_dir, 'notumor'))))
            print("Pituitary test images:", len(os.listdir(os.path.join(testing_dir, 'pituitary'))))

            print("\nTraining data:")
            print("Glioma training images:", len(os.listdir(os.path.join(training_dir, 'glioma'))))
            print("Meningioma training images:", len(os.listdir(os.path.join(training_dir, 'meningioma'))))
            print("No tumor training images:", len(os.listdir(os.path.join(training_dir, 'notumor'))))
            print("Pituitary training images:", len(os.listdir(os.path.join(training_dir, 'pituitary'))))
        except FileNotFoundError as e:
            print(f"Warning: Data directory structure not found: {e}")
