import cv2
import os

# Folders
image_folder = "dataset/images/train"
label_folder = "dataset/labels/train"

os.makedirs(label_folder, exist_ok=True)

# Supported classes
classes = {
    1: "red_square",
    2: "blue_square",
    3: "green_square",
}

# Current chosen class
current_class = 1

# For drawing
drawing = False
ix, iy = -1, -1
boxes = []      # Stores all boxes for this image
class_ids = []  # Stores class ID for each box

def draw_box(event, x, y, flags, param):
    global ix, iy, drawing, img_copy, boxes, class_ids

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy = img.copy()
            # redraw existing boxes
            for (b, cid) in zip(boxes, class_ids):
                cv2.rectangle(img_copy, (b[0], b[1]), (b[2], b[3]), (0,255,0), 2)
                cv2.putText(img_copy, classes[cid], (b[0], b[1]-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            # draw live box
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0,255,0), 2)
            cv2.putText(img_copy, classes[current_class], (ix, iy-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        boxes.append((ix, iy, x, y))
        class_ids.append(current_class)

        # Update image with permanent boxes
        img_copy = img.copy()
        for (b, cid) in zip(boxes, class_ids):
            cv2.rectangle(img_copy, (b[0], b[1]), (b[2], b[3]), (0,255,0), 2)
            cv2.putText(img_copy, classes[cid], (b[0], b[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)


# Load images
images = [f for f in os.listdir(image_folder) if f.lower().endswith(".jpg")]
images.sort()

for filename in images:
    image_path = os.path.join(image_folder, filename)
    label_path = os.path.join(label_folder, filename.replace(".jpg", ".txt"))

    img = cv2.imread(image_path)
    img_copy = img.copy()

    boxes = []
    class_ids = []

    cv2.namedWindow("Annotator")
    cv2.setMouseCallback("Annotator", draw_box)

    while True:
        display = img_copy.copy()
        cv2.putText(display, f"Class: {classes[current_class]} (1/2/3)", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(display, "S=Save  U=Undo  N=Next  Q=Quit",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow("Annotator", display)
        key = cv2.waitKey(1) & 0xFF

        # Change class
        if key in [ord('1'), ord('2'), ord('3')]:
            current_class = int(chr(key))
            print(f"Selected class: {classes[current_class]}")

        # Undo last box
        if key == ord('u') and len(boxes) > 0:
            boxes.pop()
            class_ids.pop()
            img_copy = img.copy()
            for (b, cid) in zip(boxes, class_ids):
                cv2.rectangle(img_copy, (b[0], b[1]), (b[2], b[3]), (0,255,0), 2)
                cv2.putText(img_copy, classes[cid], (b[0], b[1]-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            print("Undo last box")

        # Save labels for this image
        if key == ord('s'):
            h, w, _ = img.shape

            with open(label_path, "w") as f:
                for (b, cid) in zip(boxes, class_ids):
                    x1, y1, x2, y2 = b

                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = abs(x2 - x1) / w
                    height = abs(y2 - y1) / h

                    class_id = cid - 1  # 0-based YOLO

                    f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

            print(f"[SAVED] {label_path}")
            break

        # Next image
        if key == ord('n'):
            print(f"[NEXT IMAGE] skipping {filename}")
            break

        # Quit everything
        if key == ord('q'):
            cv2.destroyAllWindows()
            exit()

cv2.destroyAllWindows()
