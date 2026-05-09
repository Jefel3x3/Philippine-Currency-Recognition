import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths to the model and dataset
model_path = r'C:\final app\models\money_recognition_model(4) (1).h5'
dataset_path = r'C:\final app\models\dataset\train'

# Load the pre-trained model
model = load_model(model_path)

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

class_labels = list(train_generator.class_indices.keys()) 
print(f"Class labels: {class_labels}")

# Define image dimensions
target_size = (224, 224)

# Initialize webcam
cap = cv2.VideoCapture(0)

print("Starting real-time currency detection. Press 'q' to quit.")

# Define confidence threshold
confidence_threshold = 0.7

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from webcam.")
        break

    # Display the original frame


    # Preprocess the frame for model prediction
    roi = cv2.resize(frame, target_size)  # Resize to match model input size
    roi = roi.astype("float") / 255.0    # Normalize pixel values
    roi = img_to_array(roi)              # Convert to array
    roi = np.expand_dims(roi, axis=0)    # Add batch dimension

    # Make prediction
    prediction = model.predict(roi, verbose=0)
    max_confidence = np.max(prediction)  # Highest confidence score

    if max_confidence < confidence_threshold:
        label = "Detected: Unknown"
    else:
        predicted_class = class_labels[np.argmax(prediction)]  # Get class with highest confidence
        label = f"Detected: {predicted_class} Peso"

    # Display prediction on the video feed
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Real-Time Currency Recognition", frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
