import cv2
import os
from datetime import datetime

# Camera indexes (yours are 2 and 4)
camA_index = 2
camB_index = 4

# Create captures folder if it doesn't exist
os.makedirs("captures", exist_ok=True)

# Open cameras
capA = cv2.VideoCapture(camA_index, cv2.CAP_V4L2)
capB = cv2.VideoCapture(camB_index, cv2.CAP_V4L2)

# Set resolution
for cap in [capA, capB]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera A opened:", capA.isOpened())
print("Camera B opened:", capB.isOpened())

while True:
    retA, frameA = capA.read()
    retB, frameB = capB.read()

    if retA:
        cv2.imshow("Camera A", frameA)
    if retB:
        cv2.imshow("Camera B", frameB)

    key = cv2.waitKey(1) & 0xFF

    # Press S to save snapshot
    if key == ord('s'):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        fileA = f"captures/camA_{timestamp}.jpg"
        fileB = f"captures/camB_{timestamp}.jpg"

        cv2.imwrite(fileA, frameA)
        cv2.imwrite(fileB, frameB)

        print(f"Saved -> {fileA}, {fileB}")

    # Press Q to quit
    if key == ord('q'):
        break

capA.release()
capB.release()
cv2.destroyAllWindows()
