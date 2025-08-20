import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
import io
import tempfile
import os

# --- Load the Model ---
@st.cache_resource # Caches the model so it only loads once
def load_deepfake_model():
    # Make sure this path is correct for where your model is deployed
    # It should be in the same directory as app.py on GitHub
    model = tf.keras.models.load_model('deepfake_detection_model.keras')
    return model

model = load_deepfake_model()

# Define class labels (based on alphabetical order of folders: 'fake', 'real')
class_names = ['Fake', 'Real']
IMG_SIZE = (150, 150) # Must match the size used during training

# --- Preprocessing Function for a Single Image Frame ---
def preprocess_frame(frame):
    # Ensure the frame is in RGB (OpenCV reads BGR by default)
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    img = Image.fromarray(frame) # Convert numpy array to PIL Image
    img = img.resize(IMG_SIZE)   # Resize to target size
    img_array = np.array(img)    # Convert back to numpy array
    img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
    img_array = img_array / 255.0 # Normalize pixel values
    return img_array

# --- Video Frame Extraction and Prediction ---
def predict_on_video(video_file, model, num_frames_to_sample=10):
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Error: Could not open video file.")
        return None, None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Select frames evenly spaced throughout the video
    if total_frames > num_frames_to_sample:
        frame_indices = np.linspace(0, total_frames - 1, num_frames_to_sample, dtype=int)
    else:
        frame_indices = np.arange(total_frames) # Use all frames if video is very short

    predictions = []
    frames_for_display = []

    for i in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if ret:
            # Store original frame for display
            frames_for_display.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Preprocess and predict
            processed_frame = preprocess_frame(frame)
            prediction_proba = model.predict(processed_frame)[0][0]
            predictions.append(prediction_proba)
        else:
            st.warning(f"Could not read frame at index {i}. Skipping.")

    cap.release()
    tfile.close() # Close and delete the temporary file
    os.unlink(video_path)

    if not predictions:
        st.error("No frames were processed from the video.")
        return None, None
    
    # Aggregate predictions (e.g., average probability)
    avg_prediction_proba = np.mean(predictions)
    
    # Classify based on average probability
    overall_prediction_class_idx = 1 if avg_prediction_proba > 0.5 else 0
    overall_prediction_label = class_names[overall_prediction_class_idx]
    
    return overall_prediction_label, avg_prediction_proba, frames_for_display

# --- Streamlit App Layout ---
st.set_page_config(page_title="Deepfake Detection", layout="centered")

st.title('🤖 Deepfake Detection from Face Images/Videos')
st.markdown("""
    Upload a face image or a short video clip to check if it's real or fake.
    This model is trained to distinguish between authentic and AI-generated (deepfake) faces.
""")

# File uploader for both image and video
uploaded_file = st.file_uploader(
    "Choose an image or video...",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)

if uploaded_file is not None:
    file_type = uploaded_file.type.split('/')[0] # 'image' or 'video'

    if file_type == 'image':
        st.subheader("Uploaded Image:")
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)

        st.spinner("Analyzing image...")
        processed_image = preprocess_frame(np.array(image))
        prediction_proba = model.predict(processed_image)[0][0]
        
        prediction_label = class_names[1 if prediction_proba > 0.5 else 0]
        confidence = prediction_proba if prediction_label == 'Real' else (1 - prediction_proba)

        st.subheader("Prediction:")
        if prediction_label == 'Real':
            st.success(f"**Prediction: Real Face** ✅")
        else:
            st.error(f"**Prediction: Fake Face** ⚠️")
        st.write(f"Confidence: **{confidence:.2f}**")
        
        if prediction_label == 'Fake':
            st.markdown("---")
            st.markdown("🚨 **Warning:** This image shows signs of being AI-generated or manipulated. Exercise caution.")
        else:
            st.markdown("---")
            st.markdown("✨ **Result:** This image appears to be authentic.")

    elif file_type == 'video':
        st.subheader("Uploaded Video:")
        # Display the video
        st.video(uploaded_file)

        st.spinner("Analyzing video frames...")
        # Pass the uploaded file object directly to the function
        prediction_label, avg_proba, frames_for_display = predict_on_video(uploaded_file, model)
        
        if prediction_label is not None:
            confidence = avg_proba if prediction_label == 'Real' else (1 - avg_proba)

            st.subheader("Prediction:")
            if prediction_label == 'Real':
                st.success(f"**Overall Prediction: Real Face** ✅")
            else:
                st.error(f"**Overall Prediction: Fake Face** ⚠️")
            st.write(f"Average Confidence: **{confidence:.2f}**")

            if prediction_label == 'Fake':
                st.markdown("---")
                st.markdown("🚨 **Warning:** This video shows signs of being AI-generated or manipulated. Exercise caution.")
            else:
                st.markdown("---")
                st.markdown("✨ **Result:** This video appears to be authentic.")
            
            # Optional: Display some sampled frames
            if frames_for_display:
                st.subheader("Sampled Frames from Video:")
                cols = st.columns(min(len(frames_for_display), 5)) # Display up to 5 frames per row
                for i, frame in enumerate(frames_for_display):
                    if i < len(cols): # Ensure we don't go out of bounds for columns
                        cols[i].image(frame, caption=f"Frame {i+1}", width=100)
                    else:
                        st.image(frame, caption=f"Frame {i+1}", width=100) # Fallback if more than 5
        else:
            st.error("Could not process video. Please try again or with a different file.")
    else:
        st.warning("Unsupported file type uploaded.")

st.markdown("---")
st.markdown("### How it works:")
st.markdown("- **Image Input:** The model analyzes the single image for deepfake artifacts.")
st.markdown("- **Video Input:** The model extracts several frames from the video, analyzes each, and then averages their predictions to determine if the video is real or fake.")
st.markdown("- **Confidence Score:** Indicates how certain the model is about its prediction. A score closer to 1.0 means higher certainty.")
st.markdown("---")
st.info("Disclaimer: This is a demo application for educational purposes. Deepfake detection is an evolving field, and predictions may not always be 100% accurate. Always consult reliable sources for verifying media content.")
