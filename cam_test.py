import cv2

DEVICES = ["/dev/video3", "/dev/video5"]

for dev in DEVICES:
    print(f"\n=== Testing camera device: {dev} ===")
    cap = cv2.VideoCapture(dev)

    opened = cap.isOpened()
    print("  Opened?", opened)

    if not opened:
        cap.release()
        continue

    ret, frame = cap.read()
    print("  Got frame?", ret)

    if ret and frame is not None:
        print("  Frame shape:", frame.shape)
    else:
        print("  No valid frame received.")

    cap.release()
