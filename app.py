"""
app.py — Streamlit demo for the natural scene image classifier.

Run locally:
    streamlit run app.py

Deploy for free:
    Push this repo to GitHub, then deploy at https://share.streamlit.io
    (see README.md for full steps)
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

IMG_SIZE = (150, 150)

st.set_page_config(page_title="Scene Classifier", page_icon="🏞️", layout="centered")


@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model("model/scene_classifier.keras")
    with open("model/class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


def predict(image: Image.Image, model, class_names):
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = tf.keras.utils.img_to_array(img)
    arr = tf.expand_dims(arr, 0)
    preds = model.predict(arr, verbose=0)[0]
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}


st.title("🏞️ Natural Scene Classifier")
st.write(
    "Upload a photo and this model will classify it into one of six categories: "
    "**buildings, forest, glacier, mountain, sea, or street**. "
    "Built with transfer learning (MobileNetV2), extending CNN concepts from "
    "Andrew Ng's Deep Learning Specialization."
)

model, class_names = load_model_and_classes()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded image", use_column_width=True)

    with col2:
        with st.spinner("Classifying..."):
            results = predict(image, model, class_names)
        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        top_class, top_conf = next(iter(sorted_results.items()))

        st.metric("Prediction", top_class.capitalize(), f"{top_conf*100:.1f}% confidence")
        st.subheader("All class probabilities")
        for cls, prob in sorted_results.items():
            st.write(f"{cls.capitalize()}")
            st.progress(prob)
else:
    st.info("Upload an image above to get a prediction.")

st.divider()
st.caption(
    "Model trained on the Intel Image Classification dataset (~25k images, 6 classes) "
    "using transfer learning from MobileNetV2 pretrained on ImageNet."
)
