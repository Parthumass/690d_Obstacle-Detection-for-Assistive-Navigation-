import cv2, time, os

def test(name, setup, secs=3):
    cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
    setup(cap)
    for _ in range(10):
        cap.read()
    n, t = 0, time.time()
    while time.time() - t < secs:
        n += cap.read()[0]
    print(f"{name}: {n / (time.time() - t):.1f} fps")
    cap.release()
    time.sleep(0.5)

F = cv2.VideoWriter_fourcc(*"MJPG")

def a(c):  # fps first
    c.set(cv2.CAP_PROP_FPS, 30)
    c.set(cv2.CAP_PROP_FOURCC, F)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def b(c):  # format first, fps set again after warmup reads
    c.set(cv2.CAP_PROP_FOURCC, F)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(5):
        c.read()
    c.set(cv2.CAP_PROP_FPS, 30)

def c_(c):  # no buffersize, fps last
    c.set(cv2.CAP_PROP_FOURCC, F)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    c.set(cv2.CAP_PROP_FPS, 30)

test("A fps first", a)
test("B fps after warmup", b)
test("C fps last no buffersize", c_)
os.system("v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0")
test("D same as C, dynamic framerate off", c_)
