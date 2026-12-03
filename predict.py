import argparse

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

MODEL_PATH = "deepfake_detection_model.keras"
IMG_SIZE = (96, 96)
CLASS_NAMES = ["Fake", "Real"]  # index 0 = fake, 1 = real (matches training)


def load_trained_model(path=MODEL_PATH):
    return load_model(path)


def preprocess_image(image_bgr):
    """Takes a BGR image (as returned by OpenCV) and prepares it exactly like training."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)  # training used RGB
    image = cv2.resize(image, IMG_SIZE)
    image = np.expand_dims(image.astype("float32"), axis=0)  # shape (1, 96, 96, 3)
    return preprocess_input(image)  # scale to [-1, 1] like MobileNetV2 expects


def predict_image(model, image_bgr):
    """Returns (label, confidence between 0 and 1)."""
    probs = model.predict(preprocess_image(image_bgr), verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a face image as real or fake.")
    parser.add_argument("image_path", help="Path to an image the model has NOT seen in training")
    args = parser.parse_args()

    img = cv2.imread(args.image_path)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image_path}")

    label, confidence = predict_image(load_trained_model(), img)
    print(f"The image is {label} (confidence: {confidence:.1%})")
