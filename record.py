import cv2, time, os, sys
out = sys.argv[1] if len(sys.argv) > 1 else "data/rec1"
secs = int(sys.argv[2]) if len(sys.argv) > 2 else 300
os.makedirs(out, exist_ok=True)
cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
t0 = last = time.time()
n = 0
while time.time() - t0 < secs:
    ok, f = cap.read()
    if not ok:
        continue
    if time.time() - last >= 1 / 6.0:
        last = time.time()
        cv2.imwrite(f"{out}/{n:05d}_{int((last - t0) * 1000):07d}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n += 1
print("saved", n, "frames to", out)
