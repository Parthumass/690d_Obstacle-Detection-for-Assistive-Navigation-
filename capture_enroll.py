import cv2, sys, os, time
name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10
src = sys.argv[3] if len(sys.argv) > 3 else "/dev/video0"
os.makedirs(f"enroll/{name}", exist_ok=True)
cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
for i in range(n):
    time.sleep(1.5)
    for _ in range(3):
        cap.read()
    ok, fr = cap.read()
    if ok:
        cv2.imwrite(f"enroll/{name}/{i:02d}.jpg", fr)
        print("saved", i)
cap.release()
