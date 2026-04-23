import os
import sys
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

def test_image(image_path, model_path='notebooks/face_mask_model_finetuned.h5'):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at '{model_path}'. Please train and save the model first.")
        return
        
    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'.")
        return

    try:
        
        model = load_model(model_path)
        
        
        img = cv2.imread(image_path)
        if img is None:
            print("Error: Could not read the image file.")
            return
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
       
        original_img = img.copy()
        
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        img = cv2.resize(img, (128, 128))  # Resize to 128x128
        img = img_to_array(img)            # Convert to numpy array
        img = np.expand_dims(img, axis=0)  # Expand dimensions to match batch format (1, 128, 128, 3)
        img = preprocess_input(img)
        
        
        prediction = model.predict(img)[0][0]
        

        
        if prediction > 0.5:
            label = "Without Mask"
        else:
            label = "With Mask"
            
        confidence = prediction if prediction > 0.5 else (1 - prediction)
        print(f"\n--- Prediction Results ---")
        print(f"Image: {image_path}")
        print(f"Result: {label}")
        print(f"Confidence: {confidence * 100:.2f}%\n")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_single_image.py <path_to_image>")
        print("Example: python test_single_image.py sample.jpg")
    else:
        test_image(sys.argv[1])
