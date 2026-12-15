import time, os, numpy as np, cv2
P = "models/yolov8n.onnx"
x = np.random.rand(1, 3, 320, 320).astype(np.float32)
n = os.cpu_count()

net = cv2.dnn.readNetFromONNX(P)
for t in (1, n):
    cv2.setNumThreads(t)
    net.setInput(x); net.forward()
    s = time.time()
    for _ in range(15):
        net.setInput(x); net.forward()
    print("opencv threads=%d: %.0f ms" % (t, (time.time() - s) / 15 * 1000))

import onnxruntime as ort
for t in sorted({1, 2, n}):
    o = ort.SessionOptions(); o.intra_op_num_threads = t
    ss = ort.InferenceSession(P, o, providers=["CPUExecutionProvider"])
    name = ss.get_inputs()[0].name
    ss.run(None, {name: x})
    s = time.time()
    for _ in range(15):
        ss.run(None, {name: x})
    print("onnxruntime threads=%d: %.0f ms" % (t, (time.time() - s) / 15 * 1000))
