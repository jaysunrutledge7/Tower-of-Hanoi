import cv2
import supervision as sv
from ultralytics import YOLO

# ------------ CONFIG ------------
CAM_INDEX = 2          # change to 4 if you want the other camera
MODEL_PATH = "best.pt" # your trained model
CONF_THRES = 0.10      # can tune between ~0.05–0.25
# -------------------------------


def main():
    # Load YOLO model
    model = YOLO(MODEL_PATH)
    class_names = model.names  # e.g. {0: 'red_square', 1: 'blue_square', 2: 'green_square'}
    print("Model classes:", class_names)

    # ---- Supervision annotators (handle version differences) ----
    if hasattr(sv, "BoxAnnotator"):
        box_annotator = sv.BoxAnnotator()
    elif hasattr(sv, "RoundBoxAnnotator"):
        box_annotator = sv.RoundBoxAnnotator()
    else:
        raise RuntimeError("No BoxAnnotator or RoundBoxAnnotator found in supervision")

    if hasattr(sv, "LabelAnnotator"):
        label_annotator = sv.LabelAnnotator()
    else:
        label_annotator = None
        print("WARNING: supervision.LabelAnnotator not found, will draw labels with OpenCV only.")

    # ---- Open camera ----
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Camera opened:", cap.isOpened())
    if not cap.isOpened():
        print(f"ERROR: Could not open camera index {CAM_INDEX}")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Run YOLO on this frame
        results = model.predict(
            source=frame,
            conf=CONF_THRES,
            iou=0.5,
            verbose=False
        )[0]

        # Convert to Supervision Detections
        detections = sv.Detections.from_ultralytics(results)

        # ------- COUNT PER CLASS -------
        counts = {name: 0 for name in class_names.values()}
        for cls_id in detections.class_id:
            name = class_names[int(cls_id)]
            counts[name] = counts.get(name, 0) + 1

        # ------- BUILD LABELS FOR EACH BOX -------
        labels = [
            f"{class_names[int(cls_id)]} {float(conf):.2f}"
            for cls_id, conf in zip(detections.class_id, detections.confidence)
        ]

        # ------- DRAW BOXES (SUPERVISION) -------
        annotated = box_annotator.annotate(
            scene=frame.copy(),
            detections=detections
        )

        # ------- DRAW LABELS (SUPERVISION or OpenCV fallback) -------
        if label_annotator is not None:
            annotated = label_annotator.annotate(
                scene=annotated,
                detections=detections,
                labels=labels
            )
        else:
            # Fallback: draw labels ourselves
            for (xyxy, label) in zip(detections.xyxy, labels):
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # ------- DRAW COUNTS AT TOP-LEFT -------
        y0 = 30
        for i, (name, cnt) in enumerate(counts.items()):
            text = f"{name}: {cnt}"
            cv2.putText(
                annotated,
                text,
                (10, y0 + 25 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # Show window
        cv2.imshow("YOLO + Supervision", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # q or ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


