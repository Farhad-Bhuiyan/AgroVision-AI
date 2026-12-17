
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌱",
    layout="wide"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "AgroVision_Final_MultiTask_CNN.keras"

CLASS_PATH = BASE_DIR / "data" / "class_names.json"

CROP_PATH = BASE_DIR / "data" / "crop_names.json"

IMG_SIZE = 224

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_agrovision_model():

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


model = load_agrovision_model()

# ==========================================
# 4. LOAD CLASS NAMES
# ==========================================

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

with open(CROP_PATH, "r") as f:
    crop_names = json.load(f)


# ==========================================
# 5. CUSTOM WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F8F2;
}

.main-title {
    color: #185C37;
    font-size: 42px;
    font-weight: bold;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #607568;
    font-size: 18px;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #DCE9DD;
    margin-bottom: 15px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🌱 AgroVision AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Plant Disease Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 7. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((IMG_SIZE, IMG_SIZE))

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# 8. PREDICTION FUNCTION
# ==========================================

def predict_plant(image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    crop_predictions = predictions["crop_output"][0]

    disease_predictions = predictions["disease_output"][0]

    crop_index = int(np.argmax(crop_predictions))

    disease_index = int(np.argmax(disease_predictions))

    crop_name = crop_names[crop_index]

    disease_name = class_names[disease_index]

    crop_confidence = float(crop_predictions[crop_index])

    disease_confidence = float(disease_predictions[disease_index])

    # Top 3 disease predictions

    top_indices = np.argsort(
        disease_predictions
    )[-3:][::-1]

    top_diseases = [
        {
            "name": class_names[i],
            "confidence": float(disease_predictions[i])
        }
        for i in top_indices
    ]

    return {
        "crop": crop_name,
        "crop_confidence": crop_confidence,
        "disease": disease_name,
        "disease_confidence": disease_confidence,
        "top_diseases": top_diseases
    }


# ==========================================
# 9. IMAGE UPLOAD SECTION
# ==========================================

st.subheader("🔍 Detect Plant Disease")

st.write(
    "Upload a plant leaf image to identify its crop "
    "and detect possible diseases."
)

uploaded_file = st.file_uploader(
    "Upload Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 10. IMAGE DISPLAY AND ANALYSIS
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            image,
            caption="Uploaded Plant Leaf",
            use_container_width=True
        )

    with col2:

        st.subheader("Image Information")

        st.write("Image width:", image.width)

        st.write("Image height:", image.height)

        st.write("Image format:", uploaded_file.type)

    if st.button(
        "Analyze Plant 🌱",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing plant image..."):

            result = predict_plant(image)

        st.success("Analysis completed successfully!")

        st.divider()

        # ==================================
        # 11. PLANT IDENTIFICATION
        # ==================================

        st.subheader("🌿 Plant Identification")

        st.markdown(
            f"## {result['crop'].replace('_', ' ')}"
        )

        st.progress(result["crop_confidence"])

        st.write(
            f"Confidence: "
            f"{result['crop_confidence'] * 100:.2f}%"
        )

        # ==================================
        # 12. DISEASE IDENTIFICATION
        # ==================================

        st.subheader("🦠 Disease Detection")

        st.markdown(
            f"## {result['disease'].replace('___', ' - ').replace('_', ' ')}"
        )

        st.progress(result["disease_confidence"])

        st.write(
            f"Confidence: "
            f"{result['disease_confidence'] * 100:.2f}%"
        )

        # ==================================
        # 13. TOP 3 PREDICTIONS
        # ==================================

        st.subheader("📊 Top 3 Disease Predictions")

        for item in result["top_diseases"]:

            disease = item["name"].replace(
                "___", " - "
            ).replace("_", " ")

            confidence = item["confidence"]

            st.write(
                f"**{disease}** — "
                f"{confidence * 100:.2f}%"
            )

            st.progress(confidence)

        st.caption(
            "Confidence scores represent the model's "
            "predicted probabilities, not guaranteed diagnoses."
        )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#607568;">

    **AgroVision AI | Plant Disease Detection System**

    Powered by Convolutional Neural Networks (CNN)

    Research prototype trained using PlantVillage dataset.

    </div>
    """,
    unsafe_allow_html=True
)
