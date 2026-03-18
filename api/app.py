from fastapi import FastAPI, UploadFile, File
import joblib
import numpy as np
from fastapi import Body
from sklearn.cluster import DBSCAN
from tensorflow.keras.models import load_model
from PIL import Image
import io



app = FastAPI()


# Load models

simple_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Simple_CNN.h5')
deep_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Deeper_CNN.h5')
optimized_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Optimized_CNN.h5')



@app.post("/brain_tumor_prediction")
async def brain_tumor_prediction(file: UploadFile = File(...)):
    """i need to give and upload my image and in response it is suppose to give me the detection by comparing the image with the trained models ( loaded model)"""
    CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    # Read the image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    # Preprocess the image to 128x128 and scale by 1./255
    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension (1, 128, 128, 3)
    
    # Get predictions from all three models
    pred_simple = simple_cnn.predict(img_array)
    pred_deep = deep_cnn.predict(img_array)
    pred_opt = optimized_cnn.predict(img_array)
    
    # Get class names
    class_simple = CLASS_NAMES[np.argmax(pred_simple)]
    class_deep = CLASS_NAMES[np.argmax(pred_deep)]
    class_opt = CLASS_NAMES[np.argmax(pred_opt)]
    
    return {
        "filename": file.filename,
        "predictions": {
            "Simple_CNN": class_simple,
            "Deeper_CNN": class_deep,
            "Optimized_CNN": class_opt
        },
        "probabilities": {
            "Simple_CNN": pred_simple[0].tolist(),
            "Deeper_CNN": pred_deep[0].tolist(),
            "Optimized_CNN": pred_opt[0].tolist()
        }
    }
