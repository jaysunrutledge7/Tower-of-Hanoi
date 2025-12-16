import cv2
from ultralytics import YOLO

# Camera indexes (adjust if needed)
CAM_A_INDEX = 2
CAM_B_INDEX = 4

# Class ID to name mapping (must match your training)
CLASS_NAMES = {
    0: "red_square",
    1: "blue_square",
    2: "green_square",
}

# Load YOLO model
model = YOLO("best.pt")

# Open cameras
capA = cv2.VideoCapture(CAM_A_INDEX, cv2.CAP_V4L2)
capB = cv2.VideoCapture(CAM_B_INDEX, cv2.CAP_V4L2)

# Set resolution (optional)
for cap in [capA, capB]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera A opened:", capA.isOpened())
print("Camera B opened:", capB.isOpened())

if not capA.isOpened() or not capB.isOpened():
    print("Error opening one or both cameras.")
    capA.release()
    capB.release()
    exit(1)

while True:
    retA, frameA = capA.read()
    retB, frameB = capB.read()

    if not retA or not retB:
        print("Failed to read from one of the cameras.")
        break

    # Run YOLO on each frame
    resultsA = model(frameA, verbose=False)[0]
    resultsB = model(frameB, verbose=False)[0]

    # Initialize counts
    countsA = {"red_square": 0, "blue_square": 0, "green_square": 0}
    countsB = {"red_square": 0, "blue_square": 0, "green_square": 0}

    # Draw boxes for camera A
    for box in resultsA.boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        if cls_id in CLASS_NAMES:
            label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
            countsA[CLASS_NAMES[cls_id]] += 1

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cv2.rectangle(frameA, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frameA, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw boxes for camera B
    for box in resultsB.boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        if cls_id in CLASS_NAMES:
            label = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
            countsB[CLASS_NAMES[cls_id]] += 1

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cv2.rectangle(frameB, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frameB, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Overlay counts on each frame
    summaryA = f"A | red: {countsA['red_square']}  blue: {countsA['blue_square']}  green: {countsA['green_square']}"
    summaryB = f"B | red: {countsB['red_square']}  blue: {countsB['blue_square']}  green: {countsB['green_square']}"

    cv2.putText(frameA, summaryA, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frameB, summaryB, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Show frames
    cv2.imshow("Camera A - YOLO", frameA)
    cv2.imshow("Camera B - YOLO", frameB)

    # Also print counts in terminal
    print(summaryA, "   |   ", summaryB, end="\r")

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

capA.release()
capB.release()
cv2.destroyAllWindows()
