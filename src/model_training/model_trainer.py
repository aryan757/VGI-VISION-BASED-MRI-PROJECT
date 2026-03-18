"""
Model Training Module
Trains CNN models for brain tumor classification
"""

import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

class ImageModelTrainer:
    """Trains compiled image classification models."""
    
    def __init__(self, model_dir):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

    def train_simple_cnn(self, model, train_generator, val_generator, epochs=8):
        print("\n--- Training Simple CNN ---")
        model.summary()
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator
        )
        return history

    def train_deeper_cnn(self, model, train_generator, val_generator, epochs=12):
        print("\n--- Training Deeper CNN ---")
        model.summary()
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=6,
            restore_best_weights=True
        )
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=[early_stopping]
        )
        return history

    def train_optimized_cnn(self, model, train_generator, val_generator, epochs=20):
        print("\n--- Training Optimized CNN ---")
        model.summary()
        
        best_save_path = os.path.join(self.model_dir, 'Optimized_CNN_best.h5')
        
        opt_callbacks = [
            EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
            ModelCheckpoint(
                best_save_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
        ]
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=opt_callbacks
        )
        
        # Plot training curves
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label='train loss')
        plt.plot(history.history['val_loss'], label='val loss')
        plt.legend()
        plt.title('Optimized CNN Loss')

        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label='train acc')
        plt.plot(history.history['val_accuracy'], label='val acc')
        plt.legend()
        plt.title('Optimized CNN Accuracy')
        
        plt.savefig(os.path.join(self.model_dir, 'optimized_cnn_training_curves.png'))
        plt.close()
        
        return history