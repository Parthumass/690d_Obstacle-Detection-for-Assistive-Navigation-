import cv2, os, pickle, logging
from config import Config
logger = logging.getLogger(__name__)
DET = os.path.join(Config.MODEL_DIR, "face_detection_yunet_2023mar.onnx")
REC = os.path.join(Config.MODEL_DIR, "face_recognition_sface_2021dec.onnx")
DB = os.path.join(Config.BASE_DIR, "data", "known_faces.pkl")
THRESH = 0.363  # SFace cosine default, tune with real clips


class FaceRecognizer:
    def __init__(self):
        self.det = cv2.FaceDetectorYN.create(DET, "", (320, 320), 0.7, 0.3, 5000)
        self.rec = cv2.FaceRecognizerSF.create(REC, "")
        self.db = {}
        if os.path.exists(DB):
            with open(DB, "rb") as f:
                self.db = pickle.load(f)
        logger.info("Face DB loaded: %s", list(self.db))

    def embed(self, img):
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        return self.rec.feature(self.rec.alignCrop(img, face))

    def identify(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        feat = self.embed(crop)
        if feat is None:
            return None
        best, bs = "unknown", -1.0
        for name, ref in self.db.items():
            s = self.rec.match(feat, ref, cv2.FaceRecognizerSF_FR_COSINE)
            if s > bs:
                best, bs = name, s
        if bs < THRESH:
            return "unknown", max(float(bs), 0.0)
        return best, float(bs)
