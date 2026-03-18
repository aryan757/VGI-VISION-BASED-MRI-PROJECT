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

# =====================================================================
# STEP 1: DATA LOADING & EXPORTATION
# =====================================================================
def explore_data(data_dir):
    print("Glioma test images:", len(os.listdir(os.path.join(data_dir, 'Testing/glioma'))))
    print("Meningioma test images:", len(os.listdir(os.path.join(data_dir, 'Testing/meningioma'))))
    print("No tumor test images:", len(os.listdir(os.path.join(data_dir, 'Testing/notumor'))))
    print("Pituitary test images:", len(os.listdir(os.path.join(data_dir, 'Testing/pituitary'))))

    print("\nTraining data:")
    print("Glioma training images:", len(os.listdir(os.path.join(data_dir, 'Training/glioma'))))
    print("Meningioma training images:", len(os.listdir(os.path.join(data_dir, 'Training/meningioma'))))
    print("No tumor training images:", len(os.listdir(os.path.join(data_dir, 'Training/notumor'))))
    print("Pituitary training images:", len(os.listdir(os.path.join(data_dir, 'Training/pituitary'))))

# =====================================================================
# STEP 2: DATA PREPROCESSING (CLEANING & GENERATORS)
# =====================================================================
def create_data_generators(data_dir):
    train_dir = os.path.join(data_dir, 'Training')
    test_dir = os.path.join(data_dir, 'Testing')

    # Data generators (resize to 128x128, normalize)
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

# =====================================================================
# STEP 4: MODEL SELECTION (PREPARE MODELS)
# =====================================================================
def build_simple_cnn():
    simple_cnn = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(4, activation='softmax')
    ])
    simple_cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return simple_cnn

def build_deeper_cnn():
    deeper_cnn = models.Sequential([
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
    deeper_cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return deeper_cnn

def build_optimized_cnn():
    optimized_cnn = models.Sequential([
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
    optimized_cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return optimized_cnn

# =====================================================================
# STEP 5 & 6: MODEL TRAINING & SAVING
# =====================================================================
def train_and_save_simple_cnn(model, train_generator, val_generator, save_path):
    print("\n--- Training Simple CNN ---")
    model.summary()
    history = model.fit(
        train_generator,
        epochs=8,
        validation_data=val_generator
    )
    model.save(save_path)
    return history

def train_and_save_deeper_cnn(model, train_generator, val_generator, save_path):
    print("\n--- Training Deeper CNN ---")
    model.summary()
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=6,
        restore_best_weights=True
    )
    history = model.fit(
        train_generator,
        epochs=12,
        validation_data=val_generator,
        callbacks=[early_stopping]
    )
    model.save(save_path)
    return history

def train_and_save_optimized_cnn(model, train_generator, val_generator, save_path, best_save_path):
    print("\n--- Training Optimized CNN ---")
    model.summary()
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
        epochs=20,
        validation_data=val_generator,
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
    
    # # Save the plot instead of plt.show()
    # plt.savefig(os.path.join(os.path.dirname(save_path), 'optimized_cnn_training_curves.png'))
    
    model.save(save_path)
    return history

# =====================================================================
# STEP 7: MODEL TESTING & EVALUATION
# =====================================================================
def evaluate_model(model_path, test_generator, model_name="Model"):
    print(f"\n--- Evaluating {model_name} ---")
    model = load_model(model_path)
    print(f"Model loaded successfully from {model_path}!")
    model.summary()

    y_pred_prob = model.predict(test_generator)
    y_pred = np.argmax(y_pred_prob, axis=1)
    y_true = test_generator.classes

    print(classification_report(y_true, y_pred, target_names=[f'Class {i}' for i in range(4)]))

# =====================================================================
# MAIN PIPELINE EXECUTION
# =====================================================================
def main():
    data_dir = '/Users/aryan/Desktop/my_ml_project_2/data/brain_tumor'
    model_dir = '/Users/aryan/Desktop/my_ml_project_2/model'
    os.makedirs(model_dir, exist_ok=True)
    
    # 1. Data Exploration
    explore_data(data_dir)
    
    # 2. Preprocessing
    train_gen, val_gen, test_gen = create_data_generators(data_dir)
    
    # 3. Build models
    simple_cnn = build_simple_cnn()
    deeper_cnn = build_deeper_cnn()
    optimized_cnn = build_optimized_cnn()
    
    # 4. Train Models
    simple_cnn_path = os.path.join(model_dir, 'Simple_CNN.h5')
    train_and_save_simple_cnn(simple_cnn, train_gen, val_gen, simple_cnn_path)
    
    deeper_cnn_path = os.path.join(model_dir, 'Deeper_CNN.h5')
    train_and_save_deeper_cnn(deeper_cnn, train_gen, val_gen, deeper_cnn_path)
    
    optimized_cnn_path = os.path.join(model_dir, 'Optimized_CNN.h5')
    optimized_best_path = os.path.join(model_dir, 'Optimized_CNN_best.h5')
    train_and_save_optimized_cnn(optimized_cnn, train_gen, val_gen, optimized_cnn_path, optimized_best_path)
    
    # 5. Evaluate Models
    evaluate_model(simple_cnn_path, test_gen, "Simple CNN")
    evaluate_model(deeper_cnn_path, test_gen, "Deeper CNN")
    
    best_opt_path = optimized_best_path if os.path.exists(optimized_best_path) else optimized_cnn_path
    evaluate_model(best_opt_path, test_gen, "Optimized CNN")

if __name__ == "__main__":
    main()
