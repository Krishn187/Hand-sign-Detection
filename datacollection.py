import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os

# Configuration
offset = 20
imgSize = 300
counter = 0

# Change this to your target folder (auto-creates)
label = "Hello"
folder = rf"C:\Users\HOME\Desktop\Hand-Sign-Detection-main\Data\Thankyou"
os.makedirs(folder, exist_ok=True)

# Initialize webcam and hand detector
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

lastSaveTime = 0  # For showing 'Saved!' message
saveDisplayDuration = 1.5  # seconds

while True:
    # Initialize currentImgWhite for this frame
    currentImgWhite = None

    success, img = cap.read()
    if not success:
        print("Failed to capture image")
        break

    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Calculate safe boundaries for cropping
        y1 = max(0, y - offset)
        y2 = min(img.shape[0], y + h + offset)  # img.shape[0] is height
        x1 = max(0, x - offset)
        x2 = min(img.shape[1], x + w + offset)  # img.shape[1] is width

        # Check if the crop region is valid
        if y1 < y2 and x1 < x2:
            imgCrop = img[y1:y2, x1:x2]
            
            # Only proceed if cropped image has valid dimensions
            if imgCrop.shape[0] > 0 and imgCrop.shape[1] > 0:
                imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                aspectRatio = h / w

                try:
                    if aspectRatio > 1:
                        k = imgSize / h
                        wCal = math.ceil(k * w)
                        imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                        wGap = math.ceil((imgSize - wCal) / 2)
                        imgWhite[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = imgSize / w
                        hCal = math.ceil(k * h)
                        imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                        hGap = math.ceil((imgSize - hCal) / 2)
                        imgWhite[hGap:hCal + hGap, :] = imgResize

                    # Show the images
                    cv2.imshow("ImageCrop", imgCrop)
                    cv2.imshow("ImageWhite", imgWhite)
                    currentImgWhite = imgWhite
                    
                except:
                    print("Error in image processing")

    # Overlay image count
    cv2.putText(img, f"Saved: {counter}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show 'Saved' confirmation if recently saved
    if time.time() - lastSaveTime < saveDisplayDuration:
        cv2.putText(img, "Image Saved!", (200, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)

    # If no hand detected, show message
    if not hands:
        cv2.putText(img, "Show your hand to the camera", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Webcam Feed", img)
    key = cv2.waitKey(1)

    if key == ord('s') and currentImgWhite is not None:
        counter += 1
        filename = os.path.join(folder, f'Image_{time.time()}.jpg')
        cv2.imwrite(filename, currentImgWhite)
        print(f"Saved {filename}")
        lastSaveTime = time.time()

    elif key == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()