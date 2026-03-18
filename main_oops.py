import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

warnings.filterwarnings('ignore')

class BrainTumorClassifierPipeline:
    def __init__(self, data_dir, model_dir):
        """
        Initialize the pipeline with directories for data and saving models.
        """
        self.data_dir = data_dir
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        # State variables
        self.train_generator = None
        self.val_generator = None
        self.test_generator = None
        
        self.simple_cnn = None
        self.deeper_cnn = None
        self.optimized_cnn = None

    # =====================================================================
    # STEP 1: DATA EXPLORATION
    # =====================================================================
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

    # =====================================================================
    # STEP 2: DATA PREPROCESSING (GENERATORS)
    # =====================================================================
    def prepare_data_generators(self):
        """Sets up the ImageDataGenerators for training, validation, and testing."""
        print("\n--- Preparing Data Generators ---")
        train_dir = os.path.join(self.data_dir, 'Training')
        test_dir = os.path.join(self.data_dir, 'Testing')

        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )

        test_datagen = ImageDataGenerator(rescale=1./255)

        self.train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            subset='training'
        )

        self.val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            subset='validation'
        )

        self.test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=(128, 128),
            batch_size=32,
            class_mode="categorical",
            shuffle=False
        )

    # =====================================================================
    # STEP 3: MODEL CONFIGURATIONS
    # =====================================================================
    def build_simple_cnn(self):
        """Builds and compiles a basic CNN."""
        print("\n--- Building Simple CNN ---")
        model = models.Sequential([
            layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
            layers.MaxPooling2D((2,2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(4, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        self.simple_cnn = model
        return model

    def build_deeper_cnn(self):
        """Builds and compiles a deeper CNN structure."""
        print("\n--- Building Deeper CNN ---")
        model = models.Sequential([
            layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(64, (3,3), activation='relu'),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(128, (3,3), activation='relu'),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(256, (3,3), activation='relu'),
            layers.MaxPooling2D((2,2)),
            layers.Conv2D(512, (3,3), activation='relu'),
            layers.MaxPooling2D((2,2)),
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.Dense(4, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        self.deeper_cnn = model
        return model

    def build_optimized_cnn(self):
        """Builds and compiles a CNN with BatchNormalization and Dropout."""
        print("\n--- Building Optimized CNN ---")
        model = models.Sequential([
            layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2,2)),
            layers.Dropout(0.1),

            layers.Conv2D(64, (3,3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2,2)),
            layers.Dropout(0.1),

            layers.Conv2D(128, (3,3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2,2)),
            layers.Dropout(0.1),

            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(4, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        self.optimized_cnn = model
        return model

    # =====================================================================
    # STEP 4: TRAINING ROUTINES
    # =====================================================================
    def train_simple_cnn(self, epochs=8):
        """Trains the simple CNN and saves it."""
        if self.simple_cnn is None:
            self.build_simple_cnn()
            
        print("\n--- Training Simple CNN ---")
        self.simple_cnn.summary()
        history = self.simple_cnn.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator
        )
        self.simple_cnn.save(os.path.join(self.model_dir, 'Simple_CNN.h5'))
        return history

    def train_deeper_cnn(self, epochs=12):
        """Trains the deeper CNN with basic early stopping and saves it."""
        if self.deeper_cnn is None:
            self.build_deeper_cnn()
            
        print("\n--- Training Deeper CNN ---")
        self.deeper_cnn.summary()
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=6,
            restore_best_weights=True
        )
        history = self.deeper_cnn.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=[early_stopping]
        )
        self.deeper_cnn.save(os.path.join(self.model_dir, 'Deeper_CNN.h5'))
        return history

    def train_optimized_cnn(self, epochs=20):
        """Trains the optimized CNN with checkpoints and LR reduction, and saves plots."""
        if self.optimized_cnn is None:
            self.build_optimized_cnn()
            
        print("\n--- Training Optimized CNN ---")
        self.optimized_cnn.summary()
        
        save_path = os.path.join(self.model_dir, 'Optimized_CNN.h5')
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
        history = self.optimized_cnn.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=opt_callbacks
        )
        
        # Plot training curves for the optimized model
        # plt.figure(figsize=(10, 4))
        # plt.subplot(1, 2, 1)
        # plt.plot(history.history['loss'], label='train loss')
        # plt.plot(history.history['val_loss'], label='val loss')
        # plt.legend()
        # plt.title('Optimized CNN Loss')

        # plt.subplot(1, 2, 2)
        # plt.plot(history.history['accuracy'], label='train acc')
        # plt.plot(history.history['val_accuracy'], label='val acc')
        # plt.legend()
        # plt.title('Optimized CNN Accuracy')
        
        # plt.savefig(os.path.join(self.model_dir, 'optimized_cnn_training_curves.png'))
        # plt.close() # Free up memory
        
        self.optimized_cnn.save(save_path)
        return history

    # =====================================================================
    # STEP 5: EVALUATION
    # =====================================================================
    def evaluate_model(self, model_filename, model_name="Model"):
        """Loads a saved model from disk and evaluates it on the test set."""
        print(f"\n--- Evaluating {model_name} ---")
        model_path = os.path.join(self.model_dir, model_filename)
        
        if not os.path.exists(model_path):
            print(f"Error: Model file not found at {model_path}")
            return
            
        model = load_model(model_path)
        print(f"Model loaded successfully from {model_path}!")
        model.summary()

        y_pred_prob = model.predict(self.test_generator)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = self.test_generator.classes

        print(classification_report(y_true, y_pred, target_names=[f'Class {i}' for i in range(4)]))

    # =====================================================================
    # ORCHESTRATOR RUNNER
    # =====================================================================
    def run_full_pipeline(self):
        """Convenience method to run the entire pipeline from scratch."""
        self.explore_data()
        self.prepare_data_generators()
        
        # Build & Train Simple
        self.build_simple_cnn()
        self.train_simple_cnn()
        
        # Build & Train Deeper
        self.build_deeper_cnn()
        self.train_deeper_cnn()
        
        # Build & Train Optimized
        self.build_optimized_cnn()
        self.train_optimized_cnn()
        
        # Evaluate All
        self.evaluate_model('Simple_CNN.h5', "Simple CNN")
        self.evaluate_model('Deeper_CNN.h5', "Deeper CNN")
        
        # Check if the best weighted model exists
        best_opt_path = os.path.join(self.model_dir, 'Optimized_CNN_best.h5')
        if os.path.exists(best_opt_path):
            self.evaluate_model('Optimized_CNN_best.h5', "Optimized CNN (Best)")
        else:
            self.evaluate_model('Optimized_CNN.h5', "Optimized CNN (Final Epochs)")

# =====================================================================
# SCRIPT ENTRY POINT
# =====================================================================
def main():
    DATA_DIR = '/Users/aryan/Desktop/my_ml_project_2/data/brain_tumor'
    MODEL_DIR = '/Users/aryan/Desktop/my_ml_project_2/model'
    
    # Instantiate the pipeline
    pipeline = BrainTumorClassifierPipeline(data_dir=DATA_DIR, model_dir=MODEL_DIR)
    
    # Run the full pipeline
    pipeline.run_full_pipeline()

if __name__ == "__main__":
    main()
