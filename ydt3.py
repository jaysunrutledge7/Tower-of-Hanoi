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
sys.path.insert(0, str(Path(__file__).parent / "state_solutions"))

# -------------------------------------------------------
# NORMALIZE LABELS (IMPORTANT)
# -------------------------------------------------------
def norm_label(name: str) -> str:
    return name.strip().lower().replace(" ", "_")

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
CAM_INDEX = 2  # change if needed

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
    "purple_disk",
}

PEG_CLASS_NAME = norm_label("peg")
PEG_TOP_CLASS_NAME = norm_label("peg_top")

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

# -------------------------------------------------------
# DISK SIZE MAPPING (largest → smallest)
# -------------------------------------------------------
DISK_SIZE_MAP = {
    "blue_disk": 5,
    "red_disk": 4,
    "yellow_disk": 3,
    "brown_disk": 2,
    "purple_disk": 2,
    "green_disk": 1,
}

# -------------------------------------------------------
# STAGE 3 CONFIG
# -------------------------------------------------------
STARTING_PEG_POSITION = 1  # set to your "start peg" position if you enforce it
start_checked = False
last_alert_signature = None

# Disk is only "on a peg" if disk center-x lies inside the peg bbox +/- margin
PEG_X_MARGIN = 25  # 15 stricter, 35 looser

# Planner caching
last_plan_signature = None

# -------------------------------------------------------
# Snapshot folder
# -------------------------------------------------------
os.makedirs("snapshots", exist_ok=True)
snapshot_counter = 0

# Recording and timer controls
writer = None
recording = False
record_start_time = None

timer_running = False
timer_start_time = None
timer_elapsed = 0.0

# Dynamic moves for side panel
moves_display = []
scroll_offset = 0

# Completed detection
goal_reached_since = None
completed_flag = False

# State tracking
have_printed_initial = False
stop_terminal_updates = False
last_state_signature = None

# -------------------------------------------------------
# STAGE 2 helper: build numeric pegs (sorted/legalized) for snapshot solve
# -------------------------------------------------------
def build_numeric_pegs(state_json):
    pegs = []
    try:
        for peg in sorted(state_json["pegs"], key=lambda p: p["position"]):
            sizes = [DISK_SIZE_MAP.get(norm_label(d["class"]), None) for d in peg["disks"]]
            sizes = [s for s in sizes if s is not None]
            pegs.append(sorted(sizes, reverse=True))
    except Exception:
        pass
    return pegs

# -------------------------------------------------------
# STAGE 3: build physical state (BOTTOM->TOP) without sorting
#   ✅ FIXED: uses CENTER-Y ordering (more stable than bottom edge)
# -------------------------------------------------------
def build_numeric_pegs_physical(pegs_sorted):
    pegs = []
    for peg in sorted(pegs_sorted, key=lambda p: p["position"]):
        # bottom->top: bigger Y (lower on image) first
        disks_bottom_to_top = sorted(
            peg["disks"],
            key=lambda d: ((d["box"][1] + d["box"][3]) / 2),  # center_y
            reverse=True
        )

        sizes = []
        for d in disks_bottom_to_top:
            cls = norm_label(d["class"])
            if cls in DISK_SIZE_MAP:
                sizes.append(DISK_SIZE_MAP[cls])
        pegs.append(sizes)
    return pegs

# -------------------------------------------------------
# BFS successor generator (legal moves only)
# -------------------------------------------------------
def bfs_successors(state_t):
    num_pegs = len(state_t)
    s = [list(p) for p in state_t]
    out = []
    for i in range(num_pegs):
        if not s[i]:
            continue
        disk = s[i][-1]  # top disk
        for j in range(num_pegs):
            if i == j:
                continue
            if (not s[j]) or (s[j][-1] > disk):
                ns = [list(p) for p in s]
                ns[i].pop()
                ns[j].append(disk)
                out.append((disk, i, j, tuple(tuple(p) for p in ns)))
    return out

# -------------------------------------------------------
# Is stack legal? (BOTTOM->TOP)
# -------------------------------------------------------
def is_state_legal(pegs_state_bottom_to_top):
    for peg in pegs_state_bottom_to_top:
        for i in range(len(peg) - 1):
            if peg[i] < peg[i + 1]:  # bigger number means bigger disk
                return False
    return True

# -------------------------------------------------------
# Repair to nearest feasible state
# -------------------------------------------------------
def repair_moves_to_feasible(start_state_t):
    q = deque([start_state_t])
    parent = {start_state_t: None}
    move_info = {start_state_t: None}

    while q:
        st = q.popleft()
        if is_state_legal([list(p) for p in st]):
            path = []
            cur = st
            while parent[cur] is not None:
                disk, f, t = move_info[cur]
                path.append((disk, f, t))
                cur = parent[cur]
            path.reverse()
            return path, st

        for disk, f, t, nxt in bfs_successors(st):
            if nxt not in parent:
                parent[nxt] = st
                move_info[nxt] = (disk, f, t)
                q.append(nxt)

    return [], None

# -------------------------------------------------------
# Shortest path to goal from a feasible state
# Goal: all disks on peg index 1 (Peg 2)
# -------------------------------------------------------
def shortest_moves_to_goal_from_state(start_state_t):
    num_pegs = len(start_state_t)
    all_disks = sorted({d for peg in start_state_t for d in peg}, reverse=True)
    if num_pegs == 0 or not all_disks:
        return []

    goal = [[] for _ in range(num_pegs)]
    goal[1] = all_disks[:]  # bottom->top
    goal_t = tuple(tuple(p) for p in goal)

    if start_state_t == goal_t:
        return []

    q = deque([start_state_t])
    parent = {start_state_t: None}
    move_info = {start_state_t: None}

    found = False
    while q and not found:
        st = q.popleft()
        for disk, f, t, nxt in bfs_successors(st):
            if nxt not in parent:
                parent[nxt] = st
                move_info[nxt] = (disk, f, t)
                if nxt == goal_t:
                    found = True
                    break
                q.append(nxt)

    if not found:
        return []

    path = []
    cur = goal_t
    while parent[cur] is not None:
        disk, f, t = move_info[cur]
        path.append((disk, f, t))
        cur = parent[cur]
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
# VALIDATION: infeasible stacks (only)
# -------------------------------------------------------
def validate_infeasible_stacks(pegs_sorted):
    violations = []
    for peg in pegs_sorted:
        disks = peg.get("disks", [])
        if len(disks) < 2:
            continue

        # top->bottom (top has smaller center_y)
        disks_top_to_bottom = sorted(
            disks,
            key=lambda d: ((d["box"][1] + d["box"][3]) / 2)  # center_y
        )

        sizes = []
        names = []
        for d in disks_top_to_bottom:
            cls = norm_label(d["class"])
            sizes.append(DISK_SIZE_MAP.get(cls, None))
            names.append(cls)

        for i in range(len(sizes) - 1):
            top = sizes[i]
            below = sizes[i + 1]
            if top is None or below is None:
                continue
            if top > below:
                violations.append(
                    f"Infeasible on Peg {peg['position']}: '{names[i]}' on top of smaller '{names[i+1]}'"
                )
    return violations

def validate_bad_start_once(pegs_sorted, starting_peg_position):
    violations = []
    for peg in pegs_sorted:
        if peg["position"] != starting_peg_position and peg.get("disks"):
            violations.append(
                f"Bad start: disks detected on Peg {peg['position']} (expected all on Peg {starting_peg_position})."
            )
    return violations

# -------------------------------------------------------
# SIDE PANEL
# -------------------------------------------------------
def draw_side_panel(current_state, moves, height, completed, scroll_offset, invalid_msgs=None):
    width = 400
    panel = 255 * np.ones((height, width, 3), dtype=np.uint8)

    y = 30
    cv2.putText(panel, "DETECTED STATE:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y += 30

    if invalid_msgs:
        header = "PAUSED:" if any(m.startswith("PAUSED") for m in invalid_msgs) else "INVALID CONFIG:"
        cv2.putText(panel, header, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        y += 25
        for msg in invalid_msgs[:8]:
            cv2.putText(panel, f"- {msg[:48]}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            y += 18
        y += 10
    else:
        y += 10

    try:
        pegs = sorted(current_state["pegs"], key=lambda p: p["position"])
        for peg in pegs:
            disk_classes = [norm_label(d["class"]) for d in peg["disks"]]
            cv2.putText(panel, f"Peg {peg['position']}: {disk_classes}", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y += 22
    except Exception:
        cv2.putText(panel, "No state yet", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    y += 20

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
        cv2.putText(panel, msg, (text_x, text_y), font, scale, (0, 150, 0), thickness)
        return panel, scroll_offset

    cv2.putText(panel, "MOVES:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y += 35
    cv2.putText(panel, f"Total Moves: {len(moves)}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    y += 30

    line_height = 20
    max_lines = max(1, (height - y - 40) // line_height)

    if len(moves) <= max_lines:
        scroll_offset = 0
    else:
        scroll_offset = max(0, min(scroll_offset, len(moves) - max_lines))

    visible_moves = moves[scroll_offset:scroll_offset + max_lines]
    for line in visible_moves:
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 0), 1)
        y += line_height

    return panel, scroll_offset

# -------------------------------------------------------
# TIMER DISPLAY
# -------------------------------------------------------
def draw_stopwatch(frame, elapsed):
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    cv2.putText(frame, f"TIMER {mins:02d}:{secs:02d}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return frame

def draw_rec_timer(frame, start_time):
    if start_time is None:
        return frame
    elapsed = time.time() - start_time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    h, w, _ = frame.shape
    cv2.putText(frame, f"REC {mins:02d}:{secs:02d}", (w - 170, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return frame

# -------------------------------------------------------
# LOAD MODEL & CAMERA
# -------------------------------------------------------
model = YOLO("/home/isecapstone/Downloads/Honaoi_test/runs/detect/train/weights/best.pt")
print("Loaded model:", model.names)

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Camera failed to open")
    sys.exit(1)

cv2.namedWindow("YOLO Live + State", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO Live + State", 1800, 900)

print("\nControls:")
print("[t] start/pause timer")
print("[r] reset timer")
print("[v] start/stop recording")
print("UP   arrow: scroll moves up")
print("DOWN arrow: scroll moves down")
print("[q] quit\n")

current_state = {"timestamp": datetime.now().isoformat(), "total_pegs": 0, "total_disks": 0, "pegs": []}
current_invalid_msgs = []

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
            raw_name = CLASS_NAMES[int(class_id)]
            cls = norm_label(raw_name)
            filtered.append({"class": cls, "box": (x1, y1, x2, y2)})

    disks = [o for o in filtered if o["class"] in DISK_CLASS_NAMES]
    peg_tops = [o for o in filtered if o["class"] == PEG_TOP_CLASS_NAME]
    peg_bottom = [o for o in filtered if o["class"] == PEG_CLASS_NAME]
    peg_list = peg_tops if peg_tops else peg_bottom

    pegs_info = []
    for p in peg_list:
        x1, y1, x2, y2 = p["box"]
        pegs_info.append({"box": p["box"], "x_center": (x1 + x2) / 2, "y_bottom": y2, "disks": []})

    pegs_sorted = sorted(pegs_info, key=lambda p: p["x_center"], reverse=True)
    for idx, peg in enumerate(pegs_sorted, 1):
        peg["position"] = idx

    # STRICT disk-to-peg assignment (OFF-PEG => PAUSE)
    unassigned_disks = []
    for d in disks:
        dx1, dy1, dx2, dy2 = d["box"]
        cx = (dx1 + dx2) / 2
        bottom = dy2

        assigned_peg = None
        best_dist = 1e9

        for peg in pegs_sorted:
            px1, py1, px2, py2 = peg["box"]
            left = px1 - PEG_X_MARGIN
            right = px2 + PEG_X_MARGIN

            if left <= cx <= right:
                dist = abs(peg["x_center"] - cx)
                if dist < best_dist:
                    best_dist = dist
                    assigned_peg = peg

        if assigned_peg is None:
            unassigned_disks.append(d["class"])
            continue

        assigned_peg["disks"].append({"class": d["class"], "box": d["box"], "bottom": bottom})

    # keep your original "closest to peg bottom" sort for pretty state print
    for peg in pegs_sorted:
        peg["disks"].sort(key=lambda d: abs(peg["y_bottom"] - d["bottom"]))

    current_state = build_state(pegs_sorted, len(pegs_sorted), len(disks))

    peg_signature = tuple((peg["position"], tuple(norm_label(d["class"]) for d in peg["disks"])) for peg in pegs_sorted)
    paused = bool(unassigned_disks)

    # mapping for display
    disk_classes_in_state = {norm_label(d["class"]) for peg in current_state["pegs"] for d in peg["disks"]}
    size2_name = "brown_or_purple"
    if "brown_disk" in disk_classes_in_state:
        size2_name = "brown_disk"
    elif "purple_disk" in disk_classes_in_state:
        size2_name = "purple_disk"
    size_to_name = {5: "blue_disk", 4: "red_disk", 3: "yellow_disk", 2: size2_name, 1: "green_disk"}

    # PLAN (only when state changes)
    plan_signature = (paused, peg_signature)
    if plan_signature != last_plan_signature:
        last_plan_signature = plan_signature

        invalid_msgs = []
        next_moves_display = []

        if paused:
            invalid_msgs = [
                "PAUSED: disk(s) not on pegs: " + ", ".join(unassigned_disks),
                "Place disk(s) onto a peg to continue."
            ]
            next_moves_display = [
                "PAUSED - disk(s) off peg.",
                "Robot cannot pick from random positions.",
                "Move the disk(s) onto any peg."
            ]
        else:
            invalid_msgs = validate_infeasible_stacks(pegs_sorted)

            if not start_checked and pegs_sorted:
                invalid_msgs += validate_bad_start_once(pegs_sorted, STARTING_PEG_POSITION)
                start_checked = True

            start_pegs_physical = build_numeric_pegs_physical(pegs_sorted)
            start_t = tuple(tuple(p) for p in start_pegs_physical)

            # If illegal -> Fix then Resume
            if not is_state_legal(start_pegs_physical):
                fix_moves, feasible_state_t = repair_moves_to_feasible(start_t)

                if feasible_state_t is None:
                    next_moves_display = [
                        "Repair plan failed (vision order likely wrong).",
                        "Try moving the TOP disk off the bad peg,",
                        "then wait for detection to update."
                    ]
                else:
                    for i, (disk, f, t) in enumerate(fix_moves, 1):
                        next_moves_display.append(
                            f"Fix {i}: Move {size_to_name.get(disk, str(disk))} from Peg {f+1} to Peg {t+1}"
                        )
                    resume_moves = shortest_moves_to_goal_from_state(feasible_state_t)
                    for j, (disk, f, t) in enumerate(resume_moves, 1):
                        next_moves_display.append(
                            f"Resume {j}: Move {size_to_name.get(disk, str(disk))} from Peg {f+1} to Peg {t+1}"
                        )
            else:
                # Feasible -> show next moves
                next_moves = shortest_moves_to_goal_from_state(start_t)
                for k, (disk, f, t) in enumerate(next_moves, 1):
                    next_moves_display.append(
                        f"Next {k}: Move {size_to_name.get(disk, str(disk))} from Peg {f+1} to Peg {t+1}"
                    )

        moves_display = next_moves_display
        current_invalid_msgs = invalid_msgs

        alert_signature = tuple(invalid_msgs)
        if invalid_msgs and alert_signature != last_alert_signature:
            print("\n===== STATE ALERT =====")
            for v in invalid_msgs:
                print(" -", v)
            last_alert_signature = alert_signature
        elif not invalid_msgs:
            last_alert_signature = None

    # GOAL CHECK (physical)
    numeric_pegs_physical = build_numeric_pegs_physical(pegs_sorted)
    all_disks = sorted({d for peg in numeric_pegs_physical for d in peg}, reverse=True)
    num_pegs = len(numeric_pegs_physical)

    if num_pegs > 0 and all_disks:
        goal_pegs = [[] for _ in range(num_pegs)]
        goal_pegs[1] = all_disks[:]  # bottom->top
        is_goal = (numeric_pegs_physical == goal_pegs)
    else:
        is_goal = False

    if paused:
        is_goal = False
        goal_reached_since = None
        completed_flag = False

    if is_goal:
        if goal_reached_since is None:
            goal_reached_since = time.time()
        else:
            if time.time() - goal_reached_since >= 3.0:
                completed_flag = True
    else:
        goal_reached_since = None
        completed_flag = False

    # DRAW
    annotated = frame.copy()
    cv2.rectangle(annotated, (REGION_X1, REGION_Y1), (REGION_X2, REGION_Y2), (255, 255, 0), 2)

    for obj in filtered:
        cls = obj["class"]
        x1, y1, x2, y2 = map(int, obj["box"])
        class_id = None
        for k, v in CLASS_NAMES.items():
            if norm_label(v) == cls:
                class_id = k
                break
        color = CLASS_COLORS.get(class_id, (0, 0, 0))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, cls, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    side_panel, scroll_offset = draw_side_panel(
        current_state, moves_display, annotated.shape[0], completed_flag, scroll_offset, invalid_msgs=current_invalid_msgs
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

    if key == 82:  # UP
        scroll_offset = max(0, scroll_offset - 1)

    if key == 84:  # DOWN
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
            print(f"Recording started: {video_name}")
        else:
            recording = False
            record_start_time = None
            if writer is not None:
                writer.release()
                writer = None
            print("Recording stopped and saved.")

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
print("\nExiting...")
