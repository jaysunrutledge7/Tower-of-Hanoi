import os
from datetime import datetime

import cv2

CAM_SOURCE = "/dev/video5"  # ✅ working camera from earlier
SAVE_DIR = "hanoi_dataset/images/train"

os.makedirs(SAVE_DIR, exist_ok=True)

def main():
    cap = cv2.VideoCapture(CAM_SOURCE)
    print(f"Opening camera {CAM_SOURCE} ->", cap.isOpened())
    if not cap.isOpened():
        raise SystemExit(f"❌ Could not open camera {CAM_SOURCE}")

    print("\nLive view opened.")
    print("Press 's' to save a snapshot into hanoi_dataset/images/train")
    print("Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ No frame received, exiting.")
            break

        cv2.imshow("Hanoi Snapshot Capture (/dev/video5)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"frame_{timestamp}.jpg"
            path = os.path.join(SAVE_DIR, filename)
            cv2.imwrite(path, frame)
            print(f"📸 Saved snapshot -> {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
