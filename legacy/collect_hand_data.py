# collect_hand_data.py
import cv2
import os

GESTURES = ['A', 'B', 'C']  # Add all gestures you want
DATA_DIR = "hand_data"
os.makedirs(DATA_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

for gesture in GESTURES:
    os.makedirs(os.path.join(DATA_DIR, gesture), exist_ok=True)
    print(f"Collecting data for gesture: {gesture}. Press 's' to save each frame, 'q' to quit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        cv2.imshow("Collecting Data", frame)
        
        key = cv2.waitKey(1)
        if key & 0xFF == ord('s'):  # Save frame
            count = len(os.listdir(os.path.join(DATA_DIR, gesture)))
            cv2.imwrite(os.path.join(DATA_DIR, gesture, f"{count}.jpg"), frame)
            print(f"Saved {gesture}/{count}.jpg")
        elif key & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
