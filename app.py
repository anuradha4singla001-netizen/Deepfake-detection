import json
import os

import cv2
import numpy as np
import streamlit as st

from inference import MODEL_PATH, load_trained_model, predict_image


@st.cache_resource  # load the model once, not on every rerun
def get_model():
    return load_trained_model(MODEL_PATH)


model = get_model()

st.markdown(
    "<h1 style='text-align: center; color: grey;'>DEEP FAKE DETECTION IN SOCIAL MEDIA CONTENT</h1>",
    unsafe_allow_html=True,
)
if os.path.exists("coverpage.png"):
    st.image("coverpage.png")

st.header("Understanding Deepfakes")
st.write(
    "Deepfakes are synthetic media where a person in an existing image or video is replaced "
    "with someone else's likeness. Leveraging deep learning, they can create highly realistic "
    "fake images and videos. While the technology has legitimate uses in entertainment and "
    "education, it can also spread misinformation and impersonate people without consent. "
    "Detection models look for subtle artifacts and inconsistencies that are often hard for "
    "the human eye to notice."
)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        st.error("Could not read this file as an image. Please try another one.")
    else:
        st.image(image, channels="BGR")
        result, confidence = predict_image(model, image)

        if result == "Fake":
            color = "red"
            description = (
                "The model classified this image as fake. Manipulated images often show "
                "mismatched facial features, unnatural lighting or shadows, or blending "
                "artifacts, patterns this model learned from its training data."
            )
        else:
            color = "green"
            description = (
                "The model classified this image as real. It did not find the manipulation "
                "patterns it learned to recognize during training."
            )

        st.markdown(f"<h1 style='color:{color};'>The image is {result}</h1>", unsafe_allow_html=True)
        st.write(f"Confidence: **{confidence:.1%}**")
        st.write(description)
        st.caption(
            "This model was trained on a small dataset of manually edited face photos. "
            "It may not detect modern AI-generated deepfakes. Treat results as indicative, not proof."
        )

st.title("Model Performance")
if os.path.exists("metrics.json"):
    with open("metrics.json") as f:
        metrics = json.load(f)
    st.markdown(f"### Test accuracy (held-out images): {metrics['test_accuracy']:.1%}")
else:
    st.info("Run train.py to generate metrics.json with the model's test accuracy.")

if os.path.exists("Figure_1.png"):
    st.markdown("### Training vs Validation Loss")
    st.image("Figure_1.png")
if os.path.exists("Figure_2.png"):
    st.markdown("### Training vs Validation Accuracy")
    st.image("Figure_2.png")
