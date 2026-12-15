import cv2, numpy as np, time
names = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
net = cv2.dnn.readNetFromONNX("models/yolov8n.onnx")
img = cv2.imread("photo.jpg"); H, W = img.shape[:2]
for run in range(3):
    t = time.time()
    net.setInput(cv2.dnn.blobFromImage(img, 1/255.0, (320, 320), swapRB=True))
    out = net.forward()[0].T
    ms = (time.time() - t) * 1000
    print(f"run {run}: shape (1,84,2100)->{out.shape}, {ms:.0f} ms")
conf = out[:, 4:].max(1); cls = out[:, 4:].argmax(1); k = conf > 0.45
boxes = [[int((x-w/2)*W/320), int((y-h/2)*H/320), int(w*W/320), int(h*H/320)] for x, y, w, h in out[k, :4]]
idx = cv2.dnn.NMSBoxes(boxes, conf[k].tolist(), 0.45, 0.5)
for i in np.array(idx).flatten():
    print(names[cls[k][i]], round(float(conf[k][i]), 2), boxes[i])
