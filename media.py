import cv2
import face_recognition
import pickle
import time
import numpy as np
import os
from datetime import datetime
import pygame
import requests
import json
import threading

# === CONFIGURATION ===
ENCODING_FILE = "face_encodings.pkl"
UNKNOWN_DIR = r"C:\Users\Sanjay B\OneDrive\Desktop\yolo\unknown_face"
ALERT_SOUND = "beep-06.wav"
TELEGRAM_BOT_TOKEN = "791_rrrrrrrrrrrrtdd"
TELEGRAM_CHAT_ID = "WERTYUIUYT"
ZONES_FILE = r"C:\Users\Sanjay B\Videos\yolo\zones.json"
IP_CAM_URL = "http://192.XXX.XXXX.XXX:8080/video"
LOG_FILE = r"C:\Users\Sanjay B\Videos\yolo\detection_log.csv"
ALERT_COOLDOWN = 5
ZONE_MARGIN = 40
RESIZE_SCALE = 0.33
PROCESS_EVERY_N_FRAMES = 3

pygame.mixer.init()
os.makedirs(UNKNOWN_DIR, exist_ok=True)

# Load zones
zones = []
if os.path.exists(ZONES_FILE):
    with open(ZONES_FILE, "r") as f:
        zones = json.load(f).get("zones", [])
else:
    print("[⚠️] Zone file not found. Continuing without zone filtering.")

# Load encodings
with open(ENCODING_FILE, "rb") as f:
    known_encodings, known_names = pickle.load(f)

# Prepare log file
if not os.path.isfile(LOG_FILE):
    with open(LOG_FILE, "w") as f:
        f.write("Name,Timestamp\n")


# === THREADED CAMERA CLASS WITH EXCEPTION HANDLING ===
class VideoStream:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.running = True
        if not self.cap.isOpened():
            print("[❌] Cannot open IP camera.")
            self.running = False
            return
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running:
            try:
                self.ret, self.frame = self.cap.read()
                if not self.ret:
                    print("[⚠️] Frame not received. Retrying...")
                    time.sleep(0.5)
                    continue
            except Exception as e:
                print("[❌] Exception in video stream thread:", e)
                self.running = False
                break
            time.sleep(0.01)

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.running = False
        self.cap.release()


def inside_zone(center, margin=ZONE_MARGIN):
    for (x1, y1, x2, y2) in zones:
        if x1 - margin <= center[0] <= x2 + margin and y1 - margin <= center[1] <= y2 + margin:
            return True
    return False


def send_alert(filepath):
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
        print("[📨] Telegram alert sent.")
    except Exception as e:
        print("[⚠️] Telegram error:", e)


# === START STREAM ===
stream = VideoStream(IP_CAM_URL)
if not stream.running:
    exit()

print("[📷] Surveillance started. Press 'q' to quit.")
last_alert_time = 0
frame_count = 0

while True:
    ret, frame = stream.read()
    if not ret or frame is None:
        print("[❌] No frame from stream.")
        break

    boxes, names = [], []
    frame_count += 1

    if frame_count % PROCESS_EVERY_N_FRAMES == 0:
        small_frame = cv2.resize(frame, (0, 0), fx=RESIZE_SCALE, fy=RESIZE_SCALE)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb_small, model="hog")
        encodings = face_recognition.face_encodings(rgb_small, boxes)

        for encoding in encodings:
            name = "Unknown"
            distances = face_recognition.face_distance(known_encodings, encoding)
            if len(distances) > 0:
                best_idx = np.argmin(distances)
                if distances[best_idx] < 0.5:  # stricter match
                    name = known_names[best_idx]
            names.append(name)

    # Draw results
    for (box, name) in zip(boxes, names):
        scale = int(1 / RESIZE_SCALE)
        top, right, bottom, left = [int(v * scale) for v in box]
        center = ((left + right) // 2, (top + bottom) // 2)

        if zones and not inside_zone(center):
            print(f"[⛔] {name} outside zone at {center}")
            continue

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        print(f"[✅] {name} detected at {center}")

        with open(LOG_FILE, "a") as log:
            log.write(f"{name},{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        if name == "Unknown" and time.time() - last_alert_time > ALERT_COOLDOWN:
            last_alert_time = time.time()
            unknown_folder = os.path.join(UNKNOWN_DIR, datetime.now().strftime("%Y-%m-%d"))
            os.makedirs(unknown_folder, exist_ok=True)
            filename = f"unknown_{datetime.now().strftime('%H%M%S')}.jpg"
            filepath = os.path.join(unknown_folder, filename)
            face_img = frame[top:bottom, left:right]
            cv2.imwrite(filepath, face_img)
            threading.Thread(target=send_alert, args=(filepath,), daemon=True).start()

    for (x1, y1, x2, y2) in zones:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

    cv2.imshow("📱 Phone Camera Surveillance", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

stream.stop()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("[✅] Surveillance ended.")
