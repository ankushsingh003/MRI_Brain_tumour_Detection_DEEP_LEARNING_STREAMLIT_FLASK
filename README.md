# 🧠 Brain Tumor Detection

An AI-powered web application that detects brain tumors from MRI images. This project utilizes a deep learning model (VGG16) trained on MRI scans to verify whether an image is "Healthy" or contains a "Brain Tumor".

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)

## 📖 Overview
Early detection of brain tumors is critical for effective treatment. This application provides a user-friendly interface for uploading MRI scans and receiving an instant prediction with a confidence score. It is built using **Streamlit** for the frontend and **TensorFlow/Keras** for the backend model.

## ✨ Features
- **User-friendly Interface**: Simple drag-and-drop file uploader.
- **Real-time Prediction**: Instant analysis of uploaded MRI images.
- **Confidence Score**: Displays the probability/confidence of the model's prediction.
- **Visual Feedback**: Shows the uploaded image alongside the prediction result.

## 📂 Dataset
The model was trained on the **Brain MRI Images for Brain Tumor Detection** dataset (by Navoneel Chakrabarty) available on Kaggle. It consists of cropped MRI images classified into two classes:
- **NO**: Healthy brain (no tumor)
- **YES**: Brain with a tumor

## 🧠 Model Architecture
The core of this project is a **Transfer Learning** approach using the **VGG16** architecture:
1.  **Base Model**: VGG16 (pre-trained on ImageNet), with the top layers excluded (`include_top=False`).
2.  **Fine-tuning**: The last 12 layers of the VGG16 base were unfrozen and fine-tuned to adapt to MRI features.
3.  **Custom Head**:
    - Global Average Pooling
    - Dense Layer (256 units, ReLU activation)
    - Dropout (0.5) for regularization
    - Output Layer (1 unit, Sigmoid activation for binary classification)

## ⚙️ Installation

1.  **Clone the repository** (if applicable) or navigate to the project directory:
    ```bash
    cd deep_learning_proj_1
    ```

2.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Usage

1.  **Run the Streamlit app**:
    ```bash
    streamlit run app.py
    ```

2.  **Open your browser**:
    The app typically opens at `http://localhost:8501`.

3.  **Test**:
    - Upload an MRI image (`.jpg`, `.jpeg`, or `.png`).
    - View the prediction and confidence score.

## 📁 Project Structure

```
├── app.py                  # Main Streamlit application file
├── best_vgg16_model.h5     # The trained/fine-tuned model file
├── code.ipynb              # Jupyter notebook used for training and analysis
├── requirements.txt        # List of Python dependencies
└── README.md               # Project documentation
```

## 🛠️ Technologies Used
- **Python**: Programming language.
- **TensorFlow / Keras**: Deep learning framework.
- **Streamlit**: Web application framework.
- **OpenCV & Pillow**: Image processing.
- **NumPy**: Numerical computations.
