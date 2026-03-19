import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import os
import tensorflow as tf  # Use TensorFlow Lite directly

# Use absolute paths with raw strings
model_path = r"C:\Users\rites\OneDrive\Desktop\Hand Sign\Model1\model.tflite"
labels_path = r"C:\Users\rites\OneDrive\Desktop\Hand Sign\Model1\labels.txt"

# Verify files exist before initializing
if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
    exit(1)
    
if not os.path.exists(labels_path):
    print(f"Error: Labels file not found at {labels_path}")
    exit(1)

# Load the TFLite model and allocate tensors
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]

# Load labels from file
with open(labels_path, 'r') as f:
    labels = [line.strip() for line in f.readlines()]

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
offset = 20
imgSize = 300

print("Model loaded successfully!")
print(f"Input shape: {input_details[0]['shape']}")
print(f"Labels: {labels}")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to capture image")
        continue
        
    imgOutput = img.copy()
    hands, img = detector.findHands(img)
    
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        
        # Ensure crop coordinates are within image bounds
        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(img.shape[1], x + w + offset)
        y2 = min(img.shape[0], y + h + offset)
        
        imgCrop = img[y1:y2, x1:x2]
        
        # Skip processing if crop region is empty
        if imgCrop.size == 0:
            continue
            
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        
        # Avoid division by zero
        if w == 0:
            continue
            
        aspectRatio = h / w
        
        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            if wCal > 0 and wCal <= imgSize:
                imgWhite[:, wGap:wCal + wGap] = imgResize
        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            if hCal > 0 and hCal <= imgSize:
                imgWhite[hGap:hCal + hGap, :] = imgResize
        
        # Preprocess image for model input
        model_input = cv2.resize(imgWhite, (width, height))
        model_input = np.expand_dims(model_input, axis=0)
        
        # Normalize if model expects floating point input
        if input_details[0]['dtype'] == np.float32:
            model_input = (model_input.astype(np.float32) / 127.5) - 1.0
        
        # Perform inference
        interpreter.set_tensor(input_details[0]['index'], model_input)
        interpreter.invoke()
        
        # Get output
        output_data = interpreter.get_tensor(output_details[0]['index'])
        index = np.argmax(output_data[0])
        confidence = output_data[0][index]
        
        # Ensure index is within labels range
        if 0 <= index < len(labels):
            label = labels[index]
        else:
            label = f"Unknown ({index})"
        
        # Draw UI elements
        cv2.rectangle(imgOutput, (x1, y1 - 50), 
                     (x1 + 250, y1), (0, 255, 0), cv2.FILLED)
        cv2.putText(imgOutput, f"{label} {confidence:.2f}", 
                   (x1, y1 - 10), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)
        cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow('Hand Sign Recognition', imgOutput)
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:  # Exit on 'q' or ESC
        break

cap.release()
cv2.destroyAllWindows()