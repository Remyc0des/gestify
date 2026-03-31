# Gestify - Hand Gesture Recognition for Spotify Control

A real-time hand gesture recognition system that allows you to control Spotify using hand gestures. Built with MediaPipe and OpenCV, Gestify recognizes specific hand gestures and translates them into Spotify commands.

## Features

- **Real-time gesture recognition** using MediaPipe's GestureRecognizer
- **Spotify integration** via macOS AppleScript (osascript)
- **Hand landmark detection and visualization**
- **Gesture-to-command mapping** with cooldown periods to prevent accidental triggers
- **Supported gestures:**
  - 🖐️ **Open Palm** → Play
  - ✊ **Closed Fist** → Pause
  - 👍 **Thumb Up** → Volume Up
  - 👎 **Thumb Down** → Volume Down
  - ✌️ **Victory** → Next Track

## Prerequisites

- Python 3.10+
- macOS (for Spotify control via osascript)
- Webcam for real-time gesture detection
- Spotify application installed

## Installation + Setup

1. Clone the repository:
```bash
git clone <repo-url>
cd gestify
```
2. Install Dependencies:
```bash
pip install -r requirements.txt
```
or 
```bash
pip install opencv-python mediapipe numpy pandas
```
3. download mediaPipe models: 
gesture_recognizer.task - for gesture recognition
hand_landmarker.task - for hand landmark detection
## Usage
Running the Gesture Controller (Main Application)
```bash 
python3 main.py
```
This starts the real-time gesture recognition system that:
- Opens your webcam
- Detects hand gestures
- Displays landmarks and gesture confidence scores
- Sends commands to Spotify based on recognized gestures
- Enforces a cooldown period (0.3s) between commands
- Press 'q' to exit the application
### processing training data
```bash
python3 extract_landmarks.py
```
this script:
- Loads videos from the IPN_dataset/ directory
- Extracts hand landmarks from each frame
- Creates gesture_landmarks.csv with landmark coordinates and labels
- Used for training or retraining the gesture recognizer
## Configuration
Edit these values in main.py for customization:
- cooldown (line 25): Time between commands in seconds (default: 0.3)
- model_path (line 15): Path to the gesture recognizer model
## Gesture Mapping
| Gesture   | Command | Action |
|-----------|---------|--------|
| Open_Palm | Play | Plays music if paused, opens spotify if not already opened and starts playing |
| Closed_Fist |Pause | Pauses music if playing |
| Thumb_Up | Volume Up | Increases volume by 10 |
| Thumb_Down | Volume Down | Decreases volume by 10 |
| Victory | Next Track | Skips to next track |

## Notes
- This project is macOS-specific due to the Spotify control implementation using AppleScript
- Gesture recognition works best with good lighting conditions
- The cooldown prevents accidental repeated triggers
- Ensure Spotify is running before starting the gesture controller

## A Remyc0des original
