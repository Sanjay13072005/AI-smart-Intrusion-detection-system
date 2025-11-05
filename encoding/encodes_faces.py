import face_recognition
import os
import pickle

KNOWN_FACES_DIR = r"C:\Users\Sanjay B\OneDrive\Desktop\yolo\known_face"
ENCODINGS_FILE = "face_encodings.pkl"
TELEGRAM_BOT_TOKEN = "7919287381:AAEeBCXf5tM7SVZ-HhAZxKZ1ZFkz74uqWZM"
TELEGRAM_CHAT_ID = "5288367155"

known_encodings = []
known_names = []

print("[📦] Encoding faces...")

for name in os.listdir(KNOWN_FACES_DIR):
    person_dir = os.path.join(KNOWN_FACES_DIR, name)
    if not os.path.isdir(person_dir):
        continue

    for filename in os.listdir(person_dir):
        filepath = os.path.join(person_dir, filename)
        image = face_recognition.load_image_file(filepath)
        face_locations = face_recognition.face_locations(image)

        if len(face_locations) == 0:
            print(f"[⚠️] No face in {filepath}")
            continue

        encodings = face_recognition.face_encodings(image, face_locations)

        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(name)

# Save encodings to file
with open(ENCODINGS_FILE, "wb") as f:
    pickle.dump((known_encodings, known_names), f)

print(f"[✅] Encoded {len(known_encodings)} faces and saved to {ENCODINGS_FILE}")
