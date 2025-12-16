import cv2
from ultralytics import YOLO
import supervision as sv


# ----------------------
# CONFIG
# ----------------------
CAM_INDEX = 5  # try 2 first, change to 4 if needed

# Class mapping MUST match your training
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
# ADJUSTABLE DETECTION REGION (VISIBLE RECTANGLE)
# ----------------------
REGION_X1 = 250
REGION_Y1 = 150
REGION_X2 = 950
REGION_Y2 = 550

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

bounding_box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

# COLORS for each class
CLASS_COLORS = {
    0: (255, 0, 0),     # blue_disk
    1: (42, 42, 165),   # brown_disk
    2: (0, 255, 0),     # green_disk
    3: (203, 192, 255), # peg
    4: (0, 0, 0),       # peg_top
    5: (255, 0, 255),   # purple disk
    6: (0, 0, 255),     # red_disk
    7: (0, 255, 255),   # yellow_disk
}

if not cap.isOpened():
    print(f"❌ Could not open camera index {CAM_INDEX}")
    exit(1)

print(f"✅ Camera {CAM_INDEX} opened")

# ----------------------
# MAIN LOOP
# ----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    H, W, _ = frame.shape

    # YOLO inference
    results = model.predict(
        source=frame,
        conf=0.6,
        iou=0.45,
        verbose=False
    )[0]

    detections = sv.Detections.from_ultralytics(results)

    # ----------------------------
    # FILTER DETECTIONS BY REGION
    # ----------------------------
    filtered_objects = []

    for class_id, box in zip(detections.class_id, detections.xyxy):
        cls_name = CLASS_NAMES[int(class_id)]
        x1, y1, x2, y2 = map(float, box)

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        inside = (
            cx >= REGION_X1 and cx <= REGION_X2 and
            cy >= REGION_Y1 and cy <= REGION_Y2
        )

        if inside:
            filtered_objects.append({"class": cls_name, "box": (x1, y1, x2, y2)})

    # Replace objects with filtered ones
    objects = filtered_objects

    # ----------------------------
    # SORT DISKS AND PEGS
    # ----------------------------
    disks = [o for o in objects if o["class"] in DISK_CLASS_NAMES]
    peg_tops = [o for o in objects if o["class"] == PEG_TOP_CLASS_NAME]
    pegs_bottom = [o for o in objects if o["class"] == PEG_CLASS_NAME]

    peg_refs = peg_tops if len(peg_tops) > 0 else pegs_bottom

    total_pegs = len(peg_refs)
    total_disks = len(disks)

    # Create peg info
    pegs = []
    for peg in peg_refs:
        x1, y1, x2, y2 = peg["box"]
        pegs.append({
            "box": peg["box"],
            "x_center": (x1 + x2) / 2,
            "y_bottom": y2,
            "disks": []
        })

    # Sort pegs right to left
    pegs.sort(key=lambda p: p["x_center"], reverse=True)

    # Assign peg positions
    for i, peg in enumerate(pegs, start=1):
        peg["position"] = i

    # ----------------------------
    # CREATE INVISIBLE PEG ZONES
    # ----------------------------
    if total_pegs > 0:
        zone_width = (REGION_X2 - REGION_X1) / total_pegs
    else:
        zone_width = REGION_X2 - REGION_X1

    for peg in pegs:
        idx = peg["position"]
        left = REGION_X1 + zone_width * (idx - 1)
        right = REGION_X1 + zone_width * idx
        peg["zone"] = (left, right)

    # ----------------------------
    # ASSIGN DISKS TO PEGS (ZONE + BELOW TOP)
    # ----------------------------
    for disk in disks:
        dx1, dy1, dx2, dy2 = disk["box"]
        d_cx = (dx1 + dx2) / 2
        d_bottom = dy2

        for peg in pegs:
            zone_left, zone_right = peg["zone"]
            peg_bottom = peg["y_bottom"]

            inside_zone = (d_cx >= zone_left and d_cx <= zone_right)
            below = d_bottom > peg_bottom

            if inside_zone and below:
                peg["disks"].append({
                    "class": disk["class"],
                    "box": disk["box"],
                    "bottom": d_bottom
                })

    # Sort disks on each peg top to bottom
    for peg in pegs:
        peg_bottom = peg["y_bottom"]
        peg["disks"].sort(key=lambda d: abs(d["bottom"] - peg_bottom))

    # ----------------------------
    # PRINT RESULTS
    # ----------------------------
    print("------------------------------------------------------")
    print(f"Total pegs: {total_pegs}")
    print(f"Total disks: {total_disks}")

    if total_pegs > 0:
        print("Peg order (right to left):", [p["position"] for p in pegs])

    for peg in pegs:
        if len(peg["disks"]) == 0:
            print(f"Peg {peg['position']} has no disks.")
        else:
            print(f"Peg {peg['position']} disks:", [d["class"] for d in peg["disks"]])

    # ----------------------------
    # DRAW BOXES + REGION RECTANGLE
    # ----------------------------
    annotated_image = frame.copy()

    # Draw region rectangle (cyan)
    cv2.rectangle(
        annotated_image,
        (REGION_X1, REGION_Y1),
        (REGION_X2, REGION_Y2),
        (255, 255, 0),
        2
    )

    # Draw detected boxes
    for obj in filtered_objects:
        cls = obj["class"]
        x1, y1, x2, y2 = map(int, obj["box"])
        color = CLASS_COLORS[list(CLASS_NAMES.values()).index(cls)]
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_image, cls, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("YOLO Live - Single Camera", annotated_image)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("\nExiting.")
