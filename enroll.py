import cv2, os, glob, pickle, numpy as np
from face_recog import FaceRecognizer, DB
fr = FaceRecognizer()
db = {}
for name in sorted(os.listdir("enroll")):
    d = os.path.join("enroll", name)
    if not os.path.isdir(d):
        continue
    feats = []
    for p in glob.glob(d + "/*"):
        img = cv2.imread(p)
        f = fr.embed(img) if img is not None else None
        if f is None:
            print("no face:", p)
            continue
        feats.append(f)
    if feats:
        db[name] = np.mean(feats, axis=0).astype(np.float32)
        print(name, len(feats), "photos")
os.makedirs(os.path.dirname(DB), exist_ok=True)
with open(DB, "wb") as f:
    pickle.dump(db, f)
print("saved", list(db))
