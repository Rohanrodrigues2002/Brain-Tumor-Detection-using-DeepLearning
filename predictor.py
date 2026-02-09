import os
import numpy as np
from keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "VGG16_BrainTumor_Final_CPU.h5")
IMAGE_DIR = os.path.join(BASE_DIR, "images")

# Load model once
saved_model = load_model(MODEL_PATH)


def check(input_img):
    """
    Predicts if an image has a brain tumor.
    Returns:
        status (bool): True = Tumor, False = No Tumor
        confidence (float): Confidence percentage
    """

    img_path = os.path.join(IMAGE_DIR, input_img)
    print("Processing image:", img_path)

    # Load image
    img = image.load_img(img_path, target_size=(224, 224))
    img = image.img_to_array(img)

    # IMPORTANT: VGG16 preprocessing
    img = preprocess_input(img)

    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    print("Input shape:", img.shape)

    # Predict
    prediction = saved_model.predict(img)[0][0]

    # Threshold
    is_tumor = prediction >= 0.5

    # Confidence calculation
    confidence = prediction * 100 if is_tumor else (1 - prediction) * 100
    confidence = round(confidence, 2)

    print("Raw prediction:", prediction)
    print("Tumor Detected:", is_tumor)
    print("Confidence (%):", confidence)

    return is_tumor, confidence
