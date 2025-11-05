import cv2
import json

zones = []
drawing = False
start_point = ()

def draw_rectangle(event, x, y, flags, param):
    global drawing, start_point, zones

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_point = (x, y)
        zones.append((start_point[0], start_point[1], end_point[0], end_point[1]))
        print(f"[ZONE SAVED] {zones[-1]}")

# === Webcam from laptop to draw ===
cap = cv2.VideoCapture(0)
cv2.namedWindow("Draw Zones")
cv2.setMouseCallback("Draw Zones", draw_rectangle)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    temp = frame.copy()
    for (x1, y1, x2, y2) in zones:
        cv2.rectangle(temp, (x1, y1), (x2, y2), (255, 255, 0), 2)

    cv2.imshow("Draw Zones", temp)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# === Save the zones to zones.json ===
with open("zones.json", "w") as f:
    json.dump(zones, f)

print("[✅] Zones saved to zones.json")
# Save webcam resolution
frame_height, frame_width = frame.shape[:2]
resolution = (frame_width, frame_height)

# Save zones + resolution
data = {
    "resolution": resolution,
    "zones": zones
}

with open("zones.json", "w") as f:
    json.dump(data, f)

print("[✅] Zones and resolution saved to zones.json")

