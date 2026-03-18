"""
ML Pipeline Orchestrator
Main entry point that coordinates all pipeline steps
"""

import os
import warnings
from data_loading.data_loader import DataLoader
from data_preprocessing.data_preprocessor import DataPreprocessor
from model_selection.model_selector import ModelSelector
from model_training.model_trainer import ImageModelTrainer
from model_saving.model_saver import ModelSaver
from model_testing.model_evaluator import ModelEvaluator

warnings.filterwarnings('ignore')


def main():
    DATA_DIR = '/Users/aryan/Desktop/my_ml_project_2/data/brain_tumor'
    MODEL_DIR = '/Users/aryan/Desktop/my_ml_project_2/model'
    
    # 1. Data Loading / Exploration
    loader = DataLoader(DATA_DIR)
    loader.explore_data()
    
    # 2. Data Preprocessing
    preprocessor = DataPreprocessor(DATA_DIR)
    train_gen, val_gen, test_gen = preprocessor.prepare_data_generators()

    # 3. Model Building
    selector = ModelSelector()
    simple_cnn = selector.build_simple_cnn()
    deeper_cnn = selector.build_deeper_cnn()
    optimized_cnn = selector.build_optimized_cnn()
    
    # Init training/saving components
    trainer = ImageModelTrainer(MODEL_DIR)
    saver = ModelSaver(MODEL_DIR)

    # 4. Model Training & Saving
    # Simple CNN
    trainer.train_simple_cnn(simple_cnn, train_gen, val_gen)
    saver.save_model(simple_cnn, 'Simple_CNN.h5')
    
    # Deeper CNN
    trainer.train_deeper_cnn(deeper_cnn, train_gen, val_gen)
    saver.save_model(deeper_cnn, 'Deeper_CNN.h5')
    
    # Optimized CNN
    trainer.train_optimized_cnn(optimized_cnn, train_gen, val_gen)
    saver.save_model(optimized_cnn, 'Optimized_CNN.h5')

    # 5. Model Testing & Evaluation
    evaluator = ModelEvaluator(MODEL_DIR)
    evaluator.evaluate_model('Simple_CNN.h5', test_gen, "Simple CNN")
    evaluator.evaluate_model('Deeper_CNN.h5', test_gen, "Deeper CNN")
    
    # Check if the best weighted model exists for optimized
    best_opt_path = os.path.join(MODEL_DIR, 'Optimized_CNN_best.h5')
    if os.path.exists(best_opt_path):
        evaluator.evaluate_model('Optimized_CNN_best.h5', test_gen, "Optimized CNN (Best)")
    else:
        evaluator.evaluate_model('Optimized_CNN.h5', test_gen, "Optimized CNN (Final Epochs)")


if __name__ == "__main__":
    main()
