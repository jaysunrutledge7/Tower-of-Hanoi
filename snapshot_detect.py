import os
from datetime import datetime

import cv2
import supervision as sv
from ultralytics import YOLO

# ✅ Use the working camera we confirmed
CAM_SOURCE = "/dev/video5"

# Folder to save snapshots and annotated results
SNAP_DIR = "snapshots"
os.makedirs(SNAP_DIR, exist_ok=True)


def main():
    # Load your trained model
    model = YOLO("best.pt")
    print("Model classes:", model.names)

    # Open the camera
    cap = cv2.VideoCapture(CAM_SOURCE)
    print(f"Opening camera {CAM_SOURCE} ->", cap.isOpened())
    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open camera {CAM_SOURCE}")

    # Supervision annotators
    box_annotator = sv.RoundBoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    print("\nInstructions:")
    print("  - View live camera feed")
    print("  - Press 's' to SNAP a frame, run YOLO, draw boxes, and save images")
    print("  - Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ No frame received, exiting.")
            break

        # Just show raw live feed for now
        cv2.imshow("Live view (/dev/video5) - press 's' to snapshot, 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s"):
            # Take a snapshot of current frame
            snapshot = frame.copy()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

            raw_path = os.path.join(SNAP_DIR, f"raw_{timestamp}.jpg")
            ann_path = os.path.join(SNAP_DIR, f"annotated_{timestamp}.jpg")

            # Run YOLO on the snapshot
            results = model(snapshot, conf=0.25, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)

            # Build labels like "red_square 0.87"
            labels = [
                f"{model.names[int(class_id)]} {confidence:.2f}"
                for class_id, confidence in zip(detections.class_id, detections.confidence)
            ]

            # Optional: counts per class
            counts = {name: 0 for name in model.names.values()}
            for class_id in detections.class_id:
                name = model.names[int(class_id)]
                counts[name] += 1

            print(f"\n📸 Snapshot taken at {timestamp}")
            print("Counts in this snapshot:", counts)

            # Draw boxes + labels using supervision
            annotated = box_annotator.annotate(
                scene=snapshot.copy(),
                detections=detections,
            )
            annotated = label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels,
            )

            # Save raw and annotated images
            cv2.imwrite(raw_path, snapshot)
            cv2.imwrite(ann_path, annotated)

            print(f"Saved raw image      -> {raw_path}")
            print(f"Saved annotated image -> {ann_path}")

            # Show annotated result in a separate window
            cv2.imshow("Last annotated snapshot", annotated)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
