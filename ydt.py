import cv2
from ultralytics import YOLO
import supervision as sv
import os
import json
import time
from datetime import datetime
import sys
from pathlib import Path

# -------------------------------------------------------
# OPTIONAL: Luke's folder path
# -------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent / 'state_solutions'))

# -------------------------------------------------------
# REGION BOX (DETECTION WINDOW)
# -------------------------------------------------------
REGION_X1 = 450
REGION_Y1 = 150
REGION_X2 = 950
REGION_Y2 = 550

# -------------------------------------------------------
# CAMERA + CLASS CONFIG
# -------------------------------------------------------
CAM_INDEX = 5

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

CLASS_COLORS = {
    0: (255, 0, 0),
    1: (42, 42, 165),
    2: (0, 255, 0),
    3: (203, 192, 255),
    4: (0, 0, 0),
    5: (255, 0, 255),
    6: (0, 0, 255),
    7: (0, 255, 255),
}

# Snapshot folder
os.makedirs("snapshots", exist_ok=True)
snapshot_counter = 0

# -------------------------------------------------------
# STATE TRACKING
# -------------------------------------------------------
last_state_signature = None
have_printed_initial = False
stop_terminal_updates = False

# -------------------------------------------------------
# FUNCTIONS
# -------------------------------------------------------
def convert_to_luke_state(state_json):
    disk_map = {
    "blue_disk": 5,       # biggest
    "red_disk": 4,
    "yellow_disk": 3,
    "brown_disk": 2,
    "green_disk": 1,       # smallest
    "purple disk": 6,      # unknown – treat separately
}
    pegs = [[], [], []]
    for peg in state_json["pegs"]:
        idx = peg["position"] - 1
        if idx > 2:
            continue
        sizes = [disk_map[d["class"]] for d in peg["disks"] if d["class"] in disk_map]
        pegs[idx] = sorted(sizes, reverse=True)
    return pegs


def build_state(pegs_sorted, total_pegs, total_disks):
    state = {
        "timestamp": datetime.now().isoformat(),
        "total_pegs": total_pegs,
        "total_disks": total_disks,
        "pegs": [],
    }
    for peg in pegs_sorted:
        entry = {
            "position": peg["position"],
            "x_center": float(peg["x_center"]),
            "y_bottom": float(peg["y_bottom"]),
            "disks": [],
        }
        for d in peg["disks"]:
            entry["disks"].append({
                "class": d["class"],
                "box": [float(v) for v in d["box"]],
                "bottom": float(d["bottom"]),
            })
        state["pegs"].append(entry)
    return state


def show_hanoi_state(pegs):
    A, B, C = pegs
    print("\n-------------------------")
    print("      Tower State")
    print("-------------------------")
    print("A:", A)
    print("B:", B)
    print("C:", C)
    print("-------------------------\n")


def save_snapshot_and_run_luke(image, state):
    global snapshot_counter
    snapshot_counter += 1

    img_path = f"snapshots/snapshot_{snapshot_counter:03d}.png"
    json_path = f"snapshots/snapshot_{snapshot_counter:03d}.json"

    cv2.imwrite(img_path, image)
    with open(json_path, "w") as f:
        json.dump(state, f, indent=4)

    print("\n📸 Saved snapshot →", img_path)
    print("📝 Saved state →", json_path)

    try:
        from hanoi_state import solve_hanoi_from_image
        luke_state = convert_to_luke_state(state)

        print("\nYOLO → LUKE state:", luke_state)

        # Run Luke's solver
        moves, final_state = solve_hanoi_from_image(luke_state)

        print("\n============== HANOI MOVES ==============")

        # Copy the initial YOLO → Luke state for visualization
        current = {
            "A": luke_state[0].copy(),
            "B": luke_state[1].copy(),
            "C": luke_state[2].copy(),
        }

        show_hanoi_state([current["A"], current["B"], current["C"]])

        # NEW FIXED LOOP — handles Move objects properly
        for i, move in enumerate(moves, start=1):
            print(f"Move {i}: disk {move.disk} from {move.initial_peg} → {move.destination_peg}")

            disk = move.disk
            from_peg = move.initial_peg
            to_peg = move.destination_peg

            # simulate movement
            if not current[from_peg]:
                print("  ⚠ Illegal move detected in animation (no disk to move)")
                break

            current[from_peg].pop()
            current[to_peg].append(disk)
            current[to_peg] = sorted(current[to_peg], reverse=True)

            show_hanoi_state([current["A"], current["B"], current["C"]])
            time.sleep(0.2)

        print("\nFINAL:", final_state.pegs)

    except Exception as e:
        print("\n❌ Luke solver error:", e)


# -------------------------------------------------------
# LOAD MODEL & CAMERA
# -------------------------------------------------------
model = YOLO("/home/isecapstone/Downloads/Honaoi_test/runs/detect/train/weights/best.pt")
print("Loaded model. Classes:", model.names)

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("❌ Camera failed")
    exit()

print("✅ Camera opened")
print("Press [s] to snapshot + solve, [q] to quit")

# ============================================================================

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame failed")
        break

    results = model.predict(frame, conf=0.55, iou=0.45, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Filter into region
    filtered = []
    for class_id, box in zip(detections.class_id, detections.xyxy):
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if REGION_X1 <= cx <= REGION_X2 and REGION_Y1 <= cy <= REGION_Y2:
            filtered.append({"class": CLASS_NAMES[int(class_id)], "box": (x1, y1, x2, y2)})

    # Peg logic
    disks = [o for o in filtered if o["class"] in DISK_CLASS_NAMES]
    peg_tops = [o for o in filtered if o["class"] == PEG_TOP_CLASS_NAME]
    peg_bottom = [o for o in filtered if o["class"] == PEG_CLASS_NAME]

    peg_list = peg_tops if peg_tops else peg_bottom

    pegs_info = []
    for p in peg_list:
        x1, y1, x2, y2 = p["box"]
        pegs_info.append({
            "box": p["box"],
            "x_center": (x1 + x2) / 2,
            "y_bottom": y2,
            "disks": [],
        })

    pegs_sorted = sorted(pegs_info, key=lambda p: p["x_center"], reverse=True)

    for idx, peg in enumerate(pegs_sorted, 1):
        peg["position"] = idx

    # Assign disks to nearest peg
    for d in disks:
        dx1, dy1, dx2, dy2 = d["box"]
        center = (dx1 + dx2) / 2
        bottom = dy2

        nearest = min(pegs_sorted, key=lambda p: abs(p["x_center"] - center)) if pegs_sorted else None
        if nearest:
            nearest["disks"].append({"class": d["class"], "box": d["box"], "bottom": bottom})

    # FIXED: sort using correct y_bottom key
    for peg in pegs_sorted:
        peg["disks"].sort(key=lambda d: abs(peg["y_bottom"] - d["bottom"]))

    # -------------------------------------------------------
    # STATE PRINT LOGIC (INITIAL + CHANGE DETECTION)
    # -------------------------------------------------------
    peg_signature = [
        (peg["position"], [d["class"] for d in peg["disks"]])
        for peg in pegs_sorted
    ]

    something_visible = bool(pegs_sorted or disks)

    if not stop_terminal_updates:
        if not have_printed_initial and something_visible:
            print("\n===== INITIAL STATE DETECTED =====")
            for peg in pegs_sorted:
                print(f" Peg {peg['position']}: {[d['class'] for d in peg['disks']]}")
            print("")
            have_printed_initial = True
            last_state_signature = peg_signature
        elif peg_signature != last_state_signature:
            print("\n===== STATE CHANGED =====")
            for peg in pegs_sorted:
                print(f" Peg {peg['position']}: {[d['class'] for d in peg['disks']]}")
            print("")
            last_state_signature = peg_signature

    # Build JSON
    current_state = build_state(pegs_sorted, len(pegs_sorted), len(disks))

    # Draw overlay
    annotated = frame.copy()
    cv2.rectangle(annotated, (REGION_X1, REGION_Y1), (REGION_X2, REGION_Y2), (255, 255, 0), 2)

    for obj in filtered:
        cls = obj["class"]
        x1, y1, x2, y2 = map(int, obj["box"])
        color = CLASS_COLORS[list(CLASS_NAMES.values()).index(cls)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, cls, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("YOLO Live", annotated)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        print("\n🧠 Snapshot taken → running Luke's solver...")
        stop_terminal_updates = True
        save_snapshot_and_run_luke(annotated, current_state)

cap.release()
cv2.destroyAllWindows()
print("\nExiting.")
