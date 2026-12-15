import cv2, time
cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
cap.set(cv2.CAP_PROP_FPS, 30)
print("reported fps", cap.get(cv2.CAP_PROP_FPS))
n, t = 0, time.time()
for i in range(150):
    ok, f = cap.read()
    n += ok
    if time.time() - t >= 1:
        print("read fps", n / (time.time() - t))
        n, t = 0, time.time()
cap.release()
