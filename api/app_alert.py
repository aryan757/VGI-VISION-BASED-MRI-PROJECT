from fastapi import FastAPI, UploadFile, File, BackgroundTasks
import numpy as np
from fastapi import Body
from tensorflow.keras.models import load_model
from PIL import Image
import io
import os
import pywhatkit
import time

app = FastAPI()

# Load models
try:
    simple_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Simple_CNN.h5')
    deep_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Deeper_CNN.h5')
    optimized_cnn = load_model('/Users/aryan/Desktop/my_ml_project_2/model/Optimized_CNN.h5')
except Exception as e:
    print("Warning: Could not load models. Make sure they exist. Error:", e)


def send_whatsapp_alert(phone: str, message: str, img_path: str):
    """
    Sends a WhatsApp message with the image attachment using pywhatkit. 
    This function blocks the thread during execution as it uses pyautogui.
    """
    try:
        print(f"Sending WhatsApp alert to {phone}...")
        pywhatkit.sendwhats_image(phone, img_path, caption=message, wait_time=15, tab_close=True)
        print("Message and image sent successfully via WhatsApp!")
    except Exception as e:
        print("Error sending image via WhatsApp:", e)
        # Fallback to text message if image sending fails
        try:
            pywhatkit.sendwhatmsg_instantly(phone, message, wait_time=15, tab_close=True)
        except Exception as fallback_e:
            print("Error sending text fallback via WhatsApp:", fallback_e)
    finally:
        # Cleanup the temporary image file after sending
        # Delays deletion to ensure browser had time to read the local file
        time.sleep(10)
        if os.path.exists(img_path):
            os.remove(img_path)


@app.post("/brain_tumor_prediction")
async def brain_tumor_prediction(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """I need to give and upload my image and in response it is supposed to give me the detection by comparing the image with the trained models, along with sending a WhatsApp alert."""
    CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    # Read the image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    # Preprocess the image to 128x128 and scale by 1./255
    image_resized = image.resize((128, 128))
    img_array = np.array(image_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension (1, 128, 128, 3)
    
    # Get predictions from all three models
    pred_simple = simple_cnn.predict(img_array)
    pred_deep = deep_cnn.predict(img_array)
    pred_opt = optimized_cnn.predict(img_array)
    
    # Get class names
    class_simple = CLASS_NAMES[np.argmax(pred_simple)]
    class_deep = CLASS_NAMES[np.argmax(pred_deep)]
    class_opt = CLASS_NAMES[np.argmax(pred_opt)]
    
    # Get the maximum confidence from each model
    conf_simple = np.max(pred_simple)
    conf_deep = np.max(pred_deep)
    conf_opt = np.max(pred_opt)
    
    # Store them with their corresponding class names
    results = [
        (class_simple, conf_simple),
        (class_deep, conf_deep),
        (class_opt, conf_opt)
    ]
    
    # Select the model result with the highest confidence
    best_pred_class, best_confidence = max(results, key=lambda x: x[1])
    
    # Format message based on max confidence prediction
    confidence = best_confidence * 100
    
    phone = "+91-------"
    message = f"🚨 Urgent: {best_pred_class.capitalize()} Detected - {confidence:.2f}% Confidence\nFilename: {file.filename}\nRecommend immediate review."
    
    # Save the uploaded image temporarily to send via WhatsApp
    temp_img_path = os.path.abspath(f"temp_{file.filename}")
    image.save(temp_img_path)
    
    # Schedule WhatsApp alert as a FastApi Background Task so the response returns instantly!
    background_tasks.add_task(send_whatsapp_alert, phone, message, temp_img_path)
    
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
        },
        "alert_status": "WhatsApp notification queued in the background!"
    }
