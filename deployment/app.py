
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Bird vs Drone AI Detector",
    page_icon="🦅",
    layout="centered"
)

# -------------------------------
# PROJECT PATHS
# -------------------------------

MODEL_PATH = "resnet50_best.pth"
CLASS_PATH = "class_names.json"
CONFIG_PATH = "preprocessing.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# LOAD CLASS NAMES
# -------------------------------

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

with open(CONFIG_PATH, "r") as f:
    config = json.load(f)

# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def load_model():

    model = models.resnet50(
        weights=None
    )

    num_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(num_features, 2)
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model

model = load_model()

# -------------------------------
# IMAGE PREPROCESSING
# -------------------------------

transform = transforms.Compose([
    transforms.Resize(tuple(config["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=config["normalization_mean"],
        std=config["normalization_std"]
    )
])

# -------------------------------
# APPLICATION INTERFACE
# -------------------------------

st.title("🦅 Bird vs Drone AI Detector")

st.write(
    "An AI-powered aerial image classification system "
    "using a fine-tuned ResNet50 deep learning model."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload an aerial image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Aerial Image",
        use_container_width=True
    )

    if st.button("Detect Object", type="primary"):

        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():

            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            confidence, predicted_index = torch.max(
                probabilities,
                dim=0
            )

        predicted_class = class_names[predicted_index.item()]

        st.divider()

        st.subheader("Detection Result")

        if predicted_class == "bird":
            st.success("🦅 Prediction: BIRD")
        else:
            st.info("🚁 Prediction: DRONE")

        st.metric(
            "Prediction Confidence",
            f"{confidence.item() * 100:.2f}%"
        )

        st.subheader("Class Probabilities")

        for index, name in enumerate(class_names):

            probability = probabilities[index].item()

            st.write(f"{name.capitalize()}: {probability * 100:.2f}%")

            st.progress(probability)

        st.caption(
            "Prediction is based on the trained classification model. "
            "Confidence is not a guarantee of correctness."
        )

else:

    st.info("Please upload an aerial image to begin classification.")

st.divider()

st.caption("Bird vs Drone AI Classification | Powered by PyTorch and ResNet50")
