import onnxruntime as ort, numpy as np, time
so = ort.SessionOptions()
so.intra_op_num_threads = 4
s = ort.InferenceSession("models/yolov8n_256.onnx", so, providers=["CPUExecutionProvider"])
name = s.get_inputs()[0].name
x = np.random.rand(1, 3, 256, 256).astype(np.float32)
for _ in range(5): s.run(None, {name: x})
t = time.time()
for _ in range(30): s.run(None, {name: x})
print("ort avg ms", (time.time() - t) / 30 * 1000)
