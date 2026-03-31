from __future__ import annotations
import cv2
import numpy as np
import mediapipe as mp
from typing import Any
import os
#from mediapipe.tasks import python
#from mediapipe.tasks.python import vision
#from mediapipe.tasks.python.vision import GestureRecognizerOptions, GestureRecognizer, GestureRecognizerResult
#from mediapipe.tasks.python.vision import GestureRecognizerResult

import csv
import time

model_path = os.path.join(os.path.dirname(__file__), 'gesture_recognizer.task')
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
GestureRecognizerResult = mp.tasks.vision.GestureRecognizerResult
VisionRunningMode = mp.tasks.vision.RunningMode
cap = cv2.VideoCapture(0)
last_result = None

last_action_time = 0.0
cooldown = 0.3
def print_result(result: Any, output_image: mp.Image, timestamp_ms: int):
    #global last_result
    #last_result = result
    global last_result
    last_result = result
    

options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)
def draw_landmarks_and_label(frame, result):
    if result is None:
        return frame

    # 1. Draw landmarks
    if result.handedness and result.hand_landmarks:
        for landmarks in result.hand_landmarks:
                h, w, _ = frame.shape
                for lm in landmarks:
                    cx = int(lm.x * w)
                    cy = int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    # 2. Draw gesture label (first gesture)
    prompt = "No Current command"
    if result.gestures:
        gesture = result.gestures[0][0].category_name
        score = result.gestures[0][0].score
        global last_action_time
        current_time = time.time()
        if current_time - last_action_time > cooldown:
            state = os.popen("osascript -e 'tell application \"Spotify\" to player state'").read().strip()
            state_text = state 
            if gesture == "Open_Palm":
                prompt = "Play Command"
                if state == "paused":
                    os.system("osascript -e 'tell application \"Spotify\" to play'")
                    last_action_time = current_time
            if gesture == "Closed_Fist":
                prompt = "Pause Command"
                if state == "playing":
                    os.system("osascript -e 'tell application \"Spotify\" to pause'")
                    last_action_time = current_time
            if gesture == "Thumb_Up":
                prompt = "Volume Up Command"
                os.system("osascript -e 'set volume output volume ((output volume of (get volume settings)) + 10)'")
                last_action_time = current_time
            if gesture == "Thumb_Down":
                prompt = "Volume Down Command"
                os.system("osascript -e 'set volume output volume ((output volume of (get volume settings)) - 10)'")
                last_action_time = current_time
            if gesture == "Victory":
                prompt = "Next Track Command"
                os.system('osascript -e \'tell application "Spotify" to next track\'')
                last_action_time = current_time
            text = f"{gesture} ({score:.2f}) {prompt} {state}"



            
            
            cv2.putText(frame, text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        else:
            print("to early for a command")
            
        

    return frame

with GestureRecognizer.create_from_options(options) as recognizer:
    if not cap.isOpened(): 
        print("Cannot open camera")
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Can't recive frame (stream end?). exiting ...")
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        output_frame = draw_landmarks_and_label(frame.copy(), last_result)
        cv2.imshow("Camera", output_frame)


        ts = int(time.time() * 1000)
        recognizer.recognize_async(mp_image, ts)

        if cv2.waitKey(1) & 0xFF == ord("q"):
                break



    cap.release()
    cv2.destroyAllWindows()
    recognizer.close()

        

    



