import cv2
import mediapipe as mp
import face_recognition
import pickle
import time
import numpy as np
import os
from datetime import datetime
import pygame
import requests
import json

# === CONFIGURATION ===
ENCODING_FILE = "face_encodings.pkl"
UNKNOWN_DIR = r"C:\Users\Sanjay B\OneDrive\Desktop\yolo\unknown_face"
ALERT_SOUND = "beep-06.wav"
TELEGRAM_BOT_TOKEN = "YOUR_BOT_TOKEN"
TELEGRAM_CHAT_ID = "YOUR_CHAT_ID"
ZONES_FILE = r"C:\Users\Sanjay B\OneDrive\Desktop\yolo\zones.json"
IP_CAM_URL = "http://10.128.207.171:8080/video"
LOG_FILE = r"C:\Users\Sanjay B\OneDrive\Desktop\yolo\logs\detection_logs.csv"
ALERT_COOLDOWN = 5
ZONE_MARGIN = 40
FACE_MARGIN = 30
MATCH_THRESHOLD = 0.45  # More strict and accurate

# === INIT ===
os.makedirs(UNKNOWN_DIR, exist_ok=True)
pygame.mixer.init()

# Load encodings
try:
    with open(ENCODING_FILE, "rb") as f:
        known_encodings, known_names = pickle.load(f)
    print(f"[✅] Loaded {len(known_names)} known face(s).")
except Exception as e:
    print(f"[❌] Failed to load encodings: {e}")
    exit()

# Load zones
zones = []
if os.path.exists(ZONES_FILE):
    with open(ZONES_FILE, "r") as f:
        zones = json.load(f).get("zones", [])
    print(f"[✅] Loaded {len(zones)} zone(s).")
else:
    print("[⚠️] zones.json not found. Proceeding without zone filtering.")

# Log file setup
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w") as f:
        f.write("Name,Timestamp\n")

# MediaPipe face detection
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# Start camera
cap = cv2.VideoCapture(IP_CAM_URL)
if not cap.isOpened():
    print("[❌] Cannot open camera stream.")
    exit()

print("[📷] Surveillance started. Press 'q' to quit.")
last_alert_time = 0

def inside_zone(center):
    for (x1, y1, x2, y2) in zones:
        if x1 - ZONE_MARGIN <= center[0] <= x2 + ZONE_MARGIN and y1 - ZONE_MARGIN <= center[1] <= y2 + ZONE_MARGIN:
            return True
    return False

while True:
    ret, frame = cap.read()
    if not ret:
        print("[❌] Failed to grab frame.")
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = x1 + int(bbox.width * w)
            y2 = y1 + int(bbox.height * h)

            # Add margin
            x1m = max(0, x1 - FACE_MARGIN)
            y1m = max(0, y1 - FACE_MARGIN)
            x2m = min(w, x2 + FACE_MARGIN)
            y2m = min(h, y2 + FACE_MARGIN)

            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            if zones and not inside_zone(center):
                print(f"[⛔] Person outside zone.")
                continue

            face_crop = frame[y1m:y2m, x1m:x2m]
            if face_crop.size == 0:
                print("[⚠️] Skipped empty crop.")
                continue

            # Face recognition without resize
            rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb_face)
            encodings = face_recognition.face_encodings(rgb_face, boxes)

            name = "Unknown"
            if encodings:
                distances = face_recognition.face_distance(known_encodings, encodings[0])
                matches = face_recognition.compare_faces(known_encodings, encodings[0], tolerance=MATCH_THRESHOLD)

                if True in matches:
                    best_idx = np.argmin(distances)
                    name = known_names[best_idx]
                    print(f"[MATCH ✅] {name} | Distance: {distances[best_idx]:.3f}")
                else:
                    print(f"[MATCH ❌] Closest match distance: {np.min(distances):.3f}")

            # Draw rectangle and label
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (x1m, y1m), (x2m, y2m), color, 2)
            cv2.putText(frame, name, (x1m, y1m - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # Log detection
            with open(LOG_FILE, "a") as log:
                log.write(f"{name},{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

            # Alert for unknown
            if name == "Unknown" and time.time() - last_alert_time > ALERT_COOLDOWN:
                last_alert_time = time.time()
                folder = os.path.join(UNKNOWN_DIR, datetime.now().strftime("%Y-%m-%d"))
                os.makedirs(folder, exist_ok=True)
                filename = f"unknown_{datetime.now().strftime('%H%M%S')}.jpg"
                filepath = os.path.join(folder, filename)
                cv2.imwrite(filepath, face_crop)
                print(f"[💾] Saved unknown face to {filepath}")

                try:
                    if os.path.exists(ALERT_SOUND):
                        pygame.mixer.music.load(ALERT_SOUND)
                        pygame.mixer.music.play()
                except Exception as e:
                    print("[⚠️] Sound error:", e)

                try:
                    with open(filepath, "rb") as photo:
                        requests.post(
                            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                            data={"chat_id": TELEGRAM_CHAT_ID, "caption": "🚨 Unknown face detected!"},
                            files={"photo": photo}
                        )
                    print("[📨] Alert sent to Telegram.")
                except Exception as e:
                    print("[⚠️] Telegram error:", e)

    # Draw zones
    for (zx1, zy1, zx2, zy2) in zones:
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 255, 0), 2)

    cv2.imshow("📹 Zone Surveillance", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("[✅] Camera closed.")
