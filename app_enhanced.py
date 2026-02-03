import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="NeuroScan AI - Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 12px;
    }
    .reportview-container .markdown-text-container {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
    }
    .stProgress > div > div > div > div {
        background-color: #4CAF50;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
        background-color: white;
        text-align: center;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/clouds/200/brain.png", width=150)
    st.title("NeuroScan AI")
    st.markdown("---")
    st.info("**Model**: VGG16 (Fine-tuned)")
    st.info("**Dataset**: Brain MRI Images")
    st.markdown("---")
    st.write("### Settings")
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    st.markdown("Adjust the sensitivity of the tumor detection.")
    st.markdown("---")
    st.caption("Developed for Deep Learning Project 1")

# Main Content
st.write("# 🧠 Brain Tumor Detection System")
st.markdown("### A Deep Learning approach to medical imaging diagnosis")
st.markdown("Upload a patient's **MRI Scan** below to analyze for potential tumors. Our AI model provides an instant classification with a confidence score.")
st.markdown("---")

# Load the model
@st.cache_resource
def load_tumor_detection_model():
    model_path = 'best_vgg16_model.h5'
    try:
        model = load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_tumor_detection_model()

# Preprocessing function
def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = img_to_array(image)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# Layout: Two columns
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Upload Image")
    uploaded_file = st.file_uploader("Upload MRI (JPG, PNG)...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Patient MRI Scan', use_column_width=True)

with col2:
    st.subheader("2. Analysis Result")
    
    if uploaded_file is not None and model is not None:
        with st.spinner('Analyzing image with VGG16 model...'):
            # Preprocess and Predict
            processed_image = preprocess_image(image)
            prediction_prob = model.predict(processed_image)[0][0]
            
            # Logic
            is_tumor = prediction_prob > confidence_threshold
            
            # Display Result Card
            if is_tumor:
                confidence = prediction_prob * 100
                st.markdown(f"""
                <div class="prediction-card" style="border-left: 10px solid #FF4B4B;">
                    <h2 style="color: #FF4B4B;">⚠️ Tumor Detected</h2>
                    <p style="font-size: 18px;">The model has detected patterns consistent with a brain tumor.</p>
                    <h1 style="font-size: 48px;">{confidence:.2f}%</h1>
                    <p>Confidence Score</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                confidence = (1 - prediction_prob) * 100
                st.markdown(f"""
                <div class="prediction-card" style="border-left: 10px solid #4CAF50;">
                    <h2 style="color: #4CAF50;">✅ Healthy Brain</h2>
                    <p style="font-size: 18px;">No tumor patterns detected.</p>
                    <h1 style="font-size: 48px;">{confidence:.2f}%</h1>
                    <p>Confidence Score</p>
                </div>
                """, unsafe_allow_html=True)

            # Extra Metrics
            st.markdown("### detailed Probability")
            st.progress(float(prediction_prob), text=f"Tumor Probability: {prediction_prob:.4f}")
            
    elif uploaded_file is None:
        st.info("Please upload an MRI image to see the analysis results here.")

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>⚠️ <strong>Disclaimer</strong>: This tool is for educational purposes only and should not be used as a substitute for professional medical diagnosis.</p>
    </div>
""", unsafe_allow_html=True)
