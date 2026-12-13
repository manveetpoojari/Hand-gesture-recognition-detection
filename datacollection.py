import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os

# To start webcam and hand detector
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands= 1)

offset = 20
imgSize = 300
counter = 0

# Create folder to store collected hand gesture images
folder = r"D:\project\DATA\Three"
os.makedirs(folder, exist_ok=True)

while True:
    # Capture webcam frame and detect hand
    success, img= cap.read()
    hands , img = detector.findHands(img)

    if hands :
        # Get the detected hand and its bounding box coordinates
        hand = hands [0]
        # X-axis,Y-axis ,width,height 
        x,y,w,h = hand ['bbox']

        # Create a white background for the hand image
        imgwhite = np.ones((imgSize,imgSize,3),np.uint8)*255

        imgCrop = img[y-offset: y + h+ offset , x-offset: x + w + offset]
        imgCropShape = imgCrop.shape

        aspectratio = h/w
        if aspectratio > 1 :
            # Resize hand based on height and center
            k = imgSize / h
            wCal = math.ceil( k *w )
            imgResize = cv2.resize(imgCrop, (wCal , imgSize))
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize- wCal)/2)
            imgwhite[:,wGap : wCal + wGap] = imgResize

        else:
            # Resize hand based on width and center
            k= imgSize / w 
            hCal = math.ceil( k*h )
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))   
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize- hCal)/2)
            imgwhite[hGap : hCal + hGap, : ] = imgResize

        # Display cropped hand and resized hand images
        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', imgwhite)

    # Display the original webcam frame
    cv2.imshow("Image", img)
    key = cv2.waitKey(1) 

    # Press 's' to save the image
    if key == ord('s') and hands:
        counter += 1 

        # Generate a unique filename using the current timestamp
        filename = os.path.join(folder, f"image_{time.time()}.jpg")

        # Save the image and display saving confirmation 
        if cv2.imwrite(filename, imgwhite): 
           print(f"Saved: {filename}") 
           print(f"Image count: {counter}") 