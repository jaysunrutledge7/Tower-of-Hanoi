import cv2
cv2.imshow

camA = 2
camB = 4

capA = cv2.VideoCapture(camA, cv2.CAP_V4L2)
capB = cv2.VideoCapture(camB, cv2.CAP_V4L2)

capA.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
capA.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

capB.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
capB.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera A opened? ", capA.isOpened())
print("Camera B opened? ", capB.isOpened())

while True:
    retA, frameA = capA.read()
    retB, frameB = capB.read()

    if retA:
        cv2.imshow("Camera A (/dev/video2)", frameA)
    if retB:
        cv2.imshow("Camera B (/dev/video4)", frameB)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capA.release()
capB.release()
cv2.destroyAllWindows()
