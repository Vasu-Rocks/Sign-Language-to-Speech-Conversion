# First version (mini project, November 2025)

The original image-based approach, kept for reference. The app does not use it.

| File | What it is |
| --- | --- |
| `collect_hand_data.py` | Saves webcam frames for training |
| `detect_hand_enhanced.py` | Finds a hand by scanning the image with a small CNN |
| `hand_detector.h5` | CNN: hand or background |
| `gesture_classifier.h5` | CNN: 3 letters (A, B, C) |
| `gesture_classifier_enhanced.h5` | CNN: 26 letters |

It ran the network on every window of every frame, which is too slow for live
video. The current version replaces both steps with hand landmarks.
