import cv2
from ultralytics import YOLO
import supervision as sv
import os
import json
import time
from datetime import datetime
import sys
from pathlib import Path
import numpy as np
from collections import deque

# -------------------------------------------------------
# OPTIONAL: Luke's folder path (not used now, but left here)
# -------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent / 'state_solutions'))

# -------------------------------------------------------
# REGION BOX (DETECTION WINDOW)
# -------------------------------------------------------
REGION_X1 = 485
REGION_Y1 = 250
REGION_X2 = 950
REGION_Y2 = 650

# -------------------------------------------------------
# CAMERA + CLASS CONFIG
# -------------------------------------------------------
CAM_INDEX = 2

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

# Recording and timer controls
writer = None
recording = False
record_start_time = None

timer_running = False
timer_start_time = None
timer_elapsed = 0.0

# Dynamic solver moves for side panel
moves_display = []

# Scrolling offset for moves list
scroll_offset = 0

# Completed detection
goal_reached_since = None
completed_flag = False

# -------------------------------------------------------
# STATE TRACKING
# -------------------------------------------------------
last_state_signature = None
have_printed_initial = False
stop_terminal_updates = False

# -------------------------------------------------------
# DISK SIZE MAPPING (largest → smallest)
# -------------------------------------------------------
# blue > red > yellow > (brown == purple) > green
DISK_SIZE_MAP = {
    "blue_disk": 5,
    "red_disk": 4,
    "yellow_disk": 3,
    "brown_disk": 2,
    "purple disk": 2,   # same size as brown; only one appears at a time
    "green_disk": 1,
}

# -------------------------------------------------------
# HELPER: BUILD NUMERIC PEGS FOR SOLVER
# -------------------------------------------------------
def build_numeric_pegs(state_json):
    pegs = []

    try:
        for peg in sorted(state_json["pegs"], key=lambda p: p["position"]):
            sizes = [
                DISK_SIZE_MAP[d["class"]]
                for d in peg["disks"]
                if d["class"] in DISK_SIZE_MAP
            ]
            pegs.append(sorted(sizes, reverse=True))
    except Exception:
        pass

    return pegs

# -------------------------------------------------------
# UNIVERSAL HANOI SOLVER (GOAL PEG = INDEX 1)
# RETURNS MOVES IN TERMS OF DISK SIZE
# -------------------------------------------------------
def solve_dynamic_hanoi(pegs):
    """
    pegs: list of lists, descending [largest ... smallest]
    Returns: list of (disk_size, from_peg_index, to_peg_index)
    """

    all_disks = sorted({d for peg in pegs for d in peg}, reverse=True)
    num_pegs = len(pegs)

    if num_pegs == 0 or len(all_disks) == 0:
        return []

    # goal peg = second peg (index 1)
    goal_peg = 1

    goal_state_list = [[] for _ in range(num_pegs)]
    goal_state_list[goal_peg] = all_disks.copy()
    goal_state = tuple(tuple(p) for p in goal_state_list)

    start_state = tuple(tuple(p) for p in pegs)
    if start_state == goal_state:
        return []

    q = deque([start_state])
    parents = {start_state: None}
    move_info = {start_state: None}  # state -> (disk_size, from, to)

    def legal_moves(state):
        s = [list(p) for p in state]
        moves = []
        for i in range(num_pegs):
            if not s[i]:
                continue
            disk = s[i][-1]
            for j in range(num_pegs):
                if i == j:
                    continue
                if not s[j] or s[j][-1] > disk:
                    new_s = [list(p) for p in s]
                    new_s[i].pop()
                    new_s[j].append(disk)
                    new_s[j].sort(reverse=True)
                    moves.append(
                        (disk, i, j, tuple(tuple(p) for p in new_s))
                    )
        return moves

    found = False
    while q and not found:
        st = q.popleft()
        for disk, f, t, nxt in legal_moves(st):
            if nxt not in parents:
                parents[nxt] = st
                move_info[nxt] = (disk, f, t)
                if nxt == goal_state:
                    found = True
                    break
                q.append(nxt)

    if not found:
        return []

    # reconstruct move path
    path = []
    st = goal_state
    while parents[st] is not None:
        disk, f, t = move_info[st]
        path.append((disk, f, t))
        st = parents[st]
    path.reverse()
    return path

# -------------------------------------------------------
# BUILD STATE JSON
# -------------------------------------------------------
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

# -------------------------------------------------------
# SIDE PANEL
# -------------------------------------------------------
def draw_side_panel(current_state, moves, height, completed, scroll_offset):
    width = 400
    panel = 255 * np.ones((height, width, 3), dtype=np.uint8)

    y = 30
    cv2.putText(panel, "DETECTED STATE:", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y += 35

    # detected pegs + disks
    try:
        pegs = sorted(current_state["pegs"], key=lambda p: p["position"])
        for peg in pegs:
            disk_classes = [d["class"] for d in peg["disks"]]
            cv2.putText(panel,
                        f"Peg {peg['position']}: {disk_classes}",
                        (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1)
            y += 22
    except Exception:
        cv2.putText(panel, "No state yet", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    y += 20

    # If COMPLETED → override solver section with centered message
    if completed:
        msg = "COMPLETED!"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.2
        thickness = 3

        area_top = y
        area_bottom = height - 20
        area_height = max(1, area_bottom - area_top)

        text_size = cv2.getTextSize(msg, font, scale, thickness)[0]
        text_x = (width - text_size[0]) // 2
        text_y = area_top + area_height // 2

        cv2.putText(panel, msg, (text_x, text_y),
                    font, scale, (0, 150, 0), thickness)

        return panel, scroll_offset

    # NORMAL solver display
    cv2.putText(panel, "SOLVER MOVES:", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y += 35

    cv2.putText(panel, f"Total Moves: {len(moves)}", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    y += 30

    line_height = 20
    max_lines = max(1, (height - y - 40) // line_height)

    if len(moves) <= max_lines:
        scroll_offset = 0
    else:
        scroll_offset = max(0, min(scroll_offset, len(moves) - max_lines))

    visible_moves = moves[scroll_offset:scroll_offset + max_lines]

    for line in visible_moves:
        cv2.putText(panel, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 100, 0), 1)
        y += line_height

    return panel, scroll_offset

# -------------------------------------------------------
# TIMER DISPLAY
# -------------------------------------------------------
def draw_stopwatch(frame, elapsed):
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    cv2.putText(frame,
                f"TIMER {mins:02d}:{secs:02d}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 0), 2)
    return frame

def draw_rec_timer(frame, start_time):
    if start_time is None:
        return frame
    elapsed = time.time() - start_time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    h, w, _ = frame.shape
    cv2.putText(frame,
                f"REC {mins:02d}:{secs:02d}",
                (w - 170, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 0, 255), 2)
    return frame

# -------------------------------------------------------
# SNAPSHOT + SOLVE
# -------------------------------------------------------
def save_snapshot_and_solve(image, state):
    global snapshot_counter, moves_display, scroll_offset

    snapshot_counter += 1
    img_path = f"snapshots/snapshot_{snapshot_counter:03d}.png"
    json_path = f"snapshots/snapshot_{snapshot_counter:03d}.json"

    cv2.imwrite(img_path, image)
    with open(json_path, "w") as f:
        json.dump(state, f, indent=4)

    print("\n📸 Saved snapshot:", img_path)
    print("📝 State saved:", json_path)

    numeric_pegs = build_numeric_pegs(state)
    print("Numeric Pegs:", numeric_pegs)

    moves = solve_dynamic_hanoi(numeric_pegs)

    # choose brown or purple name for size 2 based on what is actually present
    disk_classes_in_state = {
        d["class"]
        for peg in state["pegs"]
        for d in peg["disks"]
    }

    if "brown_disk" in disk_classes_in_state:
        size2_name = "brown_disk"
    elif "purple disk" in disk_classes_in_state:
        size2_name = "purple_disk"
    else:
        size2_name = "brown_or_purple"

    size_to_name = {
        5: "blue_disk",
        4: "red_disk",
        3: "yellow_disk",
        2: size2_name,
        1: "green_disk",
    }

    moves_display = []
    for idx, (disk_size, f, t) in enumerate(moves, start=1):
        disk_name = size_to_name.get(disk_size, f"disk_{disk_size}")
        moves_display.append(
            f"Move {idx}: Move {disk_name} from Peg {f+1} to Peg {t+1}"
        )

    scroll_offset = 0

    print(f"\nTotal moves required: {len(moves)}")
    print("\n===== GENERATED MOVES =====")
    for m in moves_display:
        print(m)

# -------------------------------------------------------
# LOAD MODEL & CAMERA
# -------------------------------------------------------
model = YOLO("/home/isecapstone/Downloads/Honaoi_test/runs/detect/train/weights/best.pt")
print("Loaded model:", model.names)

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("❌ Camera failed to open")
    sys.exit(1)

cv2.namedWindow("YOLO Live + State", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO Live + State", 1800, 900)

current_state = {
    "timestamp": datetime.now().isoformat(),
    "total_pegs": 0,
    "total_disks": 0,
    "pegs": [],
}

print("\nControls:")
print("[s] snapshot + solve")
print("[t] start/pause timer")
print("[r] reset timer")
print("[v] start/stop recording")
print("UP   arrow: scroll moves up")
print("DOWN arrow: scroll moves down")
print("[q] quit\n")

# -------------------------------------------------------
# MAIN LOOP
# -------------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.55, iou=0.45, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)

    filtered = []
    for class_id, box in zip(detections.class_id, detections.xyxy):
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        if REGION_X1 <= cx <= REGION_X2 and REGION_Y1 <= cy <= REGION_Y2:
            filtered.append({"class": CLASS_NAMES[int(class_id)], "box": (x1, y1, x2, y2)})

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

    for d in disks:
        dx1, dy1, dx2, dy2 = d["box"]
        center = (dx1 + dx2) / 2
        bottom = dy2
        nearest = min(pegs_sorted, key=lambda p: abs(p["x_center"] - center)) if pegs_sorted else None
        if nearest:
            nearest["disks"].append({
                "class": d["class"],
                "box": d["box"],
                "bottom": bottom
            })

    for peg in pegs_sorted:
        peg["disks"].sort(key=lambda d: abs(peg["y_bottom"] - d["bottom"]))

    peg_signature = [(peg["position"], [d["class"] for d in peg["disks"]]) for peg in pegs_sorted]
    something_visible = bool(pegs_sorted or disks)

    if not stop_terminal_updates:
        if not have_printed_initial and something_visible:
            print("\n===== INITIAL STATE =====")
            for peg in pegs_sorted:
                print(f"Peg {peg['position']}: {[d['class'] for d in peg['disks']]}")
            print("")
            have_printed_initial = True
            last_state_signature = peg_signature
        elif peg_signature != last_state_signature:
            print("\n===== STATE CHANGED =====")
            for peg in pegs_sorted:
                print(f"Peg {peg['position']}: {[d['class'] for d in peg['disks']]}")
            print("")
            last_state_signature = peg_signature

    current_state = build_state(pegs_sorted, len(pegs_sorted), len(disks))

    numeric_pegs = build_numeric_pegs(current_state)
    all_disks = sorted({d for peg in numeric_pegs for d in peg}, reverse=True)
    num_pegs = len(numeric_pegs)

    if num_pegs > 0 and all_disks:
        goal_pegs = [[] for _ in range(num_pegs)]
        goal_pegs[1] = all_disks.copy()  # goal = peg 2 (index 1)
        is_goal = (numeric_pegs == goal_pegs)
    else:
        is_goal = False

    if is_goal:
        if goal_reached_since is None:
            goal_reached_since = time.time()
        else:
            if time.time() - goal_reached_since >= 3.0:
                completed_flag = True
    else:
        goal_reached_since = None
        completed_flag = False

    annotated = frame.copy()
    cv2.rectangle(annotated, (REGION_X1, REGION_Y1), (REGION_X2, REGION_Y2),
                  (255, 255, 0), 2)

    for obj in filtered:
        cls = obj["class"]
        x1, y1, x2, y2 = map(int, obj["box"])
        color = CLASS_COLORS[list(CLASS_NAMES.values()).index(cls)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, cls, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

    side_panel, scroll_offset = draw_side_panel(
        current_state, moves_display, annotated.shape[0], completed_flag, scroll_offset
    )

    combined = np.hstack((annotated, side_panel))

    if timer_running and timer_start_time is not None:
        display_elapsed = timer_elapsed + (time.time() - timer_start_time)
    else:
        display_elapsed = timer_elapsed
    combined = draw_stopwatch(combined, display_elapsed)

    if recording and record_start_time is not None:
        combined = draw_rec_timer(combined, record_start_time)

    cv2.imshow("YOLO Live + State", combined)

    if recording and writer is not None:
        writer.write(combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("s"):
        stop_terminal_updates = True
        save_snapshot_and_solve(combined, current_state)

    if key == ord("t"):
        if not timer_running:
            timer_running = True
            timer_start_time = time.time()
        else:
            timer_running = False
            timer_elapsed += time.time() - timer_start_time
            timer_start_time = None

    if key == ord("r"):
        timer_running = False
        timer_start_time = None
        timer_elapsed = 0.0

    # UP arrow (scroll up)
    if key == 82:  # may vary by system; works on many Linux setups
        scroll_offset = max(0, scroll_offset - 1)

    # DOWN arrow (scroll down)
    if key == 84:
        if len(moves_display) > 0:
            scroll_offset = min(len(moves_display) - 1, scroll_offset + 1)

    if key == ord("v"):
        if not recording:
            timestr = time.strftime("%Y%m%d-%H%M%S")
            video_name = f"recording_{timestr}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            h, w, _ = combined.shape
            writer = cv2.VideoWriter(video_name, fourcc, 20.0, (w, h))
            recording = True
            record_start_time = time.time()
            print(f"🎥 Recording started → {video_name}")
        else:
            recording = False
            record_start_time = None
            if writer is not None:
                writer.release()
                writer = None
            print("🛑 Recording stopped and saved.")

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
print("\nExiting...")
