from __future__ import annotations
import mediapipe as mp
import cv2
import numpy as np
import csv
from typing import Any
import pandas as pd

model_path = '/Users/remonecarter/projects/gestify/hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
GestureRecognizerResult = mp.tasks.vision.GestureRecognizerResult
VisionRunningMode = mp.tasks.vision.RunningMode
annotation = pd.read_csv('/Users/remonecarter/projects/gestify/Annot_List.txt')
video_root = '/Users/remonecarter/projects/gestify/videos/'
GestureLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
landmarker = GestureLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=model_path
                ),
            num_hands=1
            )
        )

data = []
for idx, row in annotation.iterrows():
    video_file = video_root + row["video"] + ".avi"
    label = row['label']

    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        print("Cound not open:", video_file)
        continue

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frames_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frames_rgb)
        results = landmarker.detect(mp_image)   

        if results.hand_landmarks:
            for hand_lm in results.hand_landmarks:
                print(f"Processing {video_file} {len(annotation)})")

                vec = []
                for lm in hand_lm:
                    vec.extend([lm.x, lm.y, lm.z])

                vec.append(label)
                data.append(vec)
    cap.release()
df= pd.DataFrame(data)
df.to_csv("gesture_landmarks.csv", index=False, header=False)
print("Savd gesture_landmarks.csv with", len(data), "samples!")







