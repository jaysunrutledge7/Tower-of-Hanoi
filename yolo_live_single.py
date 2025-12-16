import cv2
from ultralytics import YOLO
import supervision as sv


# ----------------------
# CONFIG
# ----------------------
CAM_INDEX = 5  # try 2 first, change to 4 if you want the other camera

# Class mapping MUST match your training
#['blue_disk', 'brown_disk', 'green_disk', 'peg', 'peg_top', 'purple disk', 'red_disk', 'yellow_disk']
CLASS_NAMES = {
    0: "blue_disk",
    1: "brown_disk",
    2: "green_disk",
    3: "peg",
    4: "peg_top",
    5: "purple disk",
    6: "red_disk",
    7: "yellow_disk", 
}

# ----------------------
# LOAD MODEL
# ----------------------
model = YOLO("/home/isecapstone/Downloads/Honaoi_test/runs/detect/train/weights/best.pt")
print("Loaded model. Classes:", model.names)

# ----------------------
# OPEN CAMERA
# ----------------------
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# supervision annotators (kept because you said no major changes)
bounding_box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# ----------------------
# COLORS for each class (BGR)
# ----------------------
CLASS_COLORS = {
    
    0: (255, 0, 0),     # blue_disk
    1: (42, 42, 165),   # brown_disk
    2: (0, 255, 0),     # green_disk
    3: (203, 192, 255), # peg (pink)
    4: (0, 0, 0),       # peg_top (black)
    5: (255, 0, 255),   # purple disk
    6: (0, 0, 255),     # red_disk
    7: (0, 255, 255),   # yellow_disk
}

if not cap.isOpened():
    print(f"❌ Could not open camera index {CAM_INDEX}")
    exit(1)

print(f"✅ Camera {CAM_INDEX} opened")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # YOLO inference
    results = model.predict(
        source=frame,
        conf=0.6,
        iou=0.45,
        verbose=False
    )[0]

    boxes = results.boxes
    num_boxes = len(boxes)
    print(num_boxes)
    print(f"Detections this frame: {num_boxes}")

    # Load detections
    detections = sv.Detections.from_ultralytics(results)

    for i in range(len(detections.xyxy)):
        print(CLASS_NAMES[detections.class_id[i]], detections.xyxy[i])

    # Build labels
    labels = [
        f"{CLASS_NAMES[class_id]} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]

    # ----------------------------
    # MANUAL COLOR DRAWING (SAFE)
    # ----------------------------
    annotated_image = frame.copy()

    for class_id, box, label in zip(detections.class_id, detections.xyxy, labels):

        x1, y1, x2, y2 = map(int, box)
        color = CLASS_COLORS[int(class_id)]

        # Draw box with chosen color
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

        # Label text above box
        label_y = y1 - 10 if y1 > 20 else y1 + 20

        cv2.putText(
            annotated_image,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    # ----------------------------
    # DISPLAY CAMERA
    # ----------------------------
    cv2.imshow("YOLO Live - Single Camera", annotated_image)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("\nExiting.")
