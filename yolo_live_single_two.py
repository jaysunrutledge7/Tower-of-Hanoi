import cv2
from ultralytics import YOLO
import supervision as sv


# ----------------------
# CONFIG
# ----------------------
#     v4l2-ctl --list-devices
CAM_INDEX = 5  # try 2 first, change to 4 if you want the other camera

# Class mapping MUST match your training
# ['blue_disk', 'brown_disk', 'green_disk', 'peg', 'peg_top', 'purple disk', 'red_disk', 'yellow_disk']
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

# Disk and peg class names for logic
DISK_CLASS_NAMES = {
    "blue_disk",
    "brown_disk",
    "green_disk",
    "red_disk",
    "yellow_disk",
    "purple disk",
}
PEG_CLASS_NAME = "peg"
PEG_TOP_CLASS_NAME = "peg_top"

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
        class_id = int(detections.class_id[i])
        print(CLASS_NAMES[class_id], detections.xyxy[i])

    # Build labels
    labels = [
        f"{CLASS_NAMES[int(class_id)]} {float(confidence):.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]

    # -------------------------------------------------
    # PEG AND DISK LOGIC
    # -------------------------------------------------

    # Convert detections into a simple list of objects
    objects = []
    for class_id, box in zip(detections.class_id, detections.xyxy):
        cls_name = CLASS_NAMES[int(class_id)]
        x1, y1, x2, y2 = map(float, box)
        objects.append(
            {
                "class": cls_name,
                "box": (x1, y1, x2, y2),
            }
        )

    # Separate disks and pegs
    disks = [obj for obj in objects if obj["class"] in DISK_CLASS_NAMES]
    peg_tops = [obj for obj in objects if obj["class"] == PEG_TOP_CLASS_NAME]
    pegs_bottom_only = [obj for obj in objects if obj["class"] == PEG_CLASS_NAME]

    # Choose which detections represent the peg positions
    # Prefer peg_top if available, otherwise use peg
    if len(peg_tops) > 0:
        peg_list = peg_tops
    else:
        peg_list = pegs_bottom_only

    total_disks = len(disks)
    total_pegs = len(peg_list)

    # Build peg info with x center and bottom y
    pegs_with_info = []
    for peg in peg_list:
        x1, y1, x2, y2 = peg["box"]
        x_center = (x1 + x2) / 2.0
        y_bottom = y2
        pegs_with_info.append(
            {
                "box": peg["box"],
                "x_center": x_center,
                "y_bottom": y_bottom,
                "disks": [],      # to be filled
            }
        )

    # Sort pegs from right to left by x_center
    pegs_sorted = sorted(pegs_with_info, key=lambda p: p["x_center"], reverse=True)

    # Give each peg a position index:
    # Peg 1 is rightmost, Peg 2 is next, and so on
    for idx, peg in enumerate(pegs_sorted, start=1):
        peg["position"] = idx

    # Assign each disk to the nearest peg in x
    if len(pegs_sorted) > 0:
        for disk in disks:
            dx1, dy1, dx2, dy2 = disk["box"]
            d_center_x = (dx1 + dx2) / 2.0
            d_bottom = dy2

            # find nearest peg in horizontal direction
            nearest_peg = min(
                pegs_sorted,
                key=lambda p: abs(p["x_center"] - d_center_x)
            )

            nearest_peg["disks"].append(
                {
                    "class": disk["class"],
                    "box": disk["box"],
                    "bottom": d_bottom,
                }
            )

    # Sort disks on each peg by how close their bottom edge is to the peg_top bottom
    # The disk whose bottom is closest to the peg bottom y is the top disk
    for peg in pegs_sorted:
        peg_bottom_y = peg["y_bottom"]
        peg["disks"].sort(
            key=lambda d: abs(peg_bottom_y - d["bottom"])
        )

    # Count how many pegs actually have one or more disks
    pegs_with_disks = [peg for peg in pegs_sorted if len(peg["disks"]) > 0]
    num_pegs_with_disks = len(pegs_with_disks)

    # ------------ PRINT OUTPUT SUMMARY FOR THIS FRAME ------------

    print("--------------------------------------------------")
    print(f"Total pegs detected this frame: {total_pegs}")
    print(f"Total disks detected this frame: {total_disks}")

    if len(pegs_sorted) > 0:
        order_desc = ", ".join([f"Peg {peg['position']}" for peg in pegs_sorted])
        print("Peg order from right to left:", order_desc)
    else:
        print("No pegs detected this frame.")

    print(f"Pegs that have at least one disk: {num_pegs_with_disks} out of {total_pegs}")

    for peg in pegs_sorted:
        if len(peg["disks"]) == 0:
            print(f"Peg {peg['position']} has no disks.")
        else:
            disk_names = [d["class"] for d in peg["disks"]]
            print(f"Peg {peg['position']} has disks (top to bottom): {disk_names}")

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
