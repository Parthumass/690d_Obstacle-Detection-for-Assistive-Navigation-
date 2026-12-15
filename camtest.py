import cv2, sys
dev = sys.argv[1]
cap = cv2.VideoCapture(int(dev) if dev.isdigit() else dev, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
ok, frame = cap.read()
print("opened:", cap.isOpened(), "frame:", ok, frame.shape if ok else None)
if ok: cv2.imwrite("test.jpg", frame)
cap.release()
