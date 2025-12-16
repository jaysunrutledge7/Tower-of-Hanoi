import cv2
from ultralytics import YOLO

model = YOLO("best.pt")   # path to your trained model

camA = cv2.VideoCapture(2, cv2.CAP_V4L2)
camB = cv2.VideoCapture(4, cv2.CAP_V4L2)

while True:
    retA, frameA = camA.read()
    retB, frameB = camB.read()

    if retA:
        resultA = model.predict(frameA, conf=0.4)
        annA = resultA[0].plot()
        cv2.imshow("YOLO Camera A", annA)

    if retB:
        resultB = model.predict(frameB, conf=0.4)
        annB = resultB[0].plot()
        cv2.imshow("YOLO Camera B", annB)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camA.release()
camB.release()
cv2.destroyAllWindows()
