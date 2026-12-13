# Import the os module to interact with operating system settings
import os
# Set TensorFlow to use legacy Keras for model compatibility
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# Import OpenCV for capturing video
import cv2
# Import HandDetector to detect and track hands using a webcam
from cvzone.HandTrackingModule import HandDetector
# Import Classifier to classify hand gestures using a trained model
from cvzone.ClassificationModule import Classifier
import numpy as np
import math



cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands= 1)


# Load the trained hand gesture classification model and its labels file
classifier = Classifier("D:/project/keras_model.h5","D:/project/labels.txt")
offset = 20
imgSize = 300
counter = 0

# Store the names of the hand gestures in the same order as in machineteachable training model
labels = ["Hi" , "Thank you" , "I love you" , "Call me" , "Toilet" , "One" , "Two" , "Three"]

# Start an infinite loop to continuously capture and process webcam frames
while True:
    success, img= cap.read()
    imgOutput =img.copy()
    hands , img = detector.findHands(img)

    if hands :
        hand = hands[0]
        # X-axis,Y-axis ,width,height 
        x,y,w,h = hand ['bbox']

        imgwhite = np.ones((imgSize,imgSize,3),np.uint8)*255

        imgCrop = img[y-offset: y + h+ offset , x-offset: x + w + offset]
        imgCropShape = imgCrop.shape

        # This helps determine whether the hand image is taller or wider
        # by calculating the aspect ratio (height divided by width)
        aspectratio = h/w

        # Check if the hand image is taller than it is wide
        if aspectratio > 1 :
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal , imgSize))
            imgResizeShape = imgResize.shape
            wGap = math.ceil((imgSize- wCal)/2)
            imgwhite[:,wGap : wCal + wGap] = imgResize

            # prediction contains the prediction scores
            # index contains the predicted gesture class
            prediction , index = classifier.getPrediction(imgwhite, draw= False)
            print(prediction, index)

        # Execute this block when the hand image is wider than it is tall
        else:
            k= imgSize / w 
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))   
            imgResizeShape = imgResize.shape
            hGap = math.ceil((imgSize- hCal)/2)
            imgwhite[hGap : hCal + hGap, : ] = imgResize
            prediction , index =classifier.getPrediction(imgwhite , draw= False)


        # -------------------- DISPLAY AND DESIGN SECTION ------------------------
        cv2.rectangle(imgOutput,(x-offset,x-offset-70),(x - offset+400, y -offset+60-50),(0,255,0),cv2.FILLED)

        cv2.putText(imgOutput,labels[index],(x,y-30), cv2.FONT_HERSHEY_COMPLEX,2,(0,0,0),2) 
        cv2.rectangle(imgOutput,(x-offset, y-offset), (x + w + offset, y+h + offset), (0,255,0),4)
        
        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', imgwhite)

# Display the final output image with the predicted gesture name
    cv2.imshow("Image", imgOutput)

    key = cv2.waitKey(1) 






