import os


class Config:
    """Central configuration for the entire Obstacle Detection System."""

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    ONNX_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")
    TENSORRT_ENGINE_PATH = os.path.join(MODEL_DIR, "best.engine")
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    LOG_FILE = os.path.join(LOG_DIR, "detections.log")
    SNAPSHOT_DIR = os.path.join(LOG_DIR, "snapshots")
    DATA_DIR = os.path.join(BASE_DIR, "data", "indoor_obstacles")
    TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
    STATIC_DIR = os.path.join(BASE_DIR, "static")

    # Camera
    CAMERA_SOURCE = "photo.jpg"  # image/video path, or "/dev/videoN" for the webcam
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS_TARGET = 15

    # YOLOv8
    CONFIDENCE_THRESHOLD = 0.45
    IOU_THRESHOLD = 0.50
    MODEL_INPUT_SIZE = 320
    USE_TENSORRT = False  # Set True after running export_tensorrt.py

    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    # Priority (higher = more dangerous)
    OBSTACLE_PRIORITY = {
        "person": 10, "dog": 8, "cat": 6,
        "car": 7, "truck": 7, "bus": 7, "bicycle": 7, "motorcycle": 7,
        "backpack": 8, "suitcase": 8, "handbag": 8,
    }
    RELEVANT_CLASSES = set(OBSTACLE_PRIORITY)  # only these are reported
    DOORBELL_EVENT_COOLDOWN = 5.0  # seconds between saved snapshots
    DEFAULT_PRIORITY = 5

    # Distance estimation thresholds (bbox area / frame area)
    DISTANCE_CLOSE_THRESHOLD = 0.15
    DISTANCE_MEDIUM_THRESHOLD = 0.05

    # Spatial zones
    ZONE_LEFT_BOUNDARY = 0.33
    ZONE_RIGHT_BOUNDARY = 0.66

    # Audio
    TTS_RATE = 170
    TTS_VOLUME = 1.0
    AUDIO_COOLDOWN = 2.5
    MAX_ALERTS_PER_CYCLE = 3

    # Flask
    FLASK_HOST = "0.0.0.0"
    FLASK_PORT = 5000
    SECRET_KEY = "offline_doorbell_2026"

    # Fine-Tuning
    FINETUNE_EPOCHS = 50
    FINETUNE_BATCH = 16
    FINETUNE_IMGSZ = 640
    FINETUNE_LR = 0.01
    FINETUNE_DATA_YAML = os.path.join(DATA_DIR, "data.yaml")

    @staticmethod
    def ensure_dirs():
        """Create every required directory if missing."""
        for d in [
            Config.MODEL_DIR, Config.LOG_DIR, Config.SNAPSHOT_DIR,
            Config.DATA_DIR, Config.TEMPLATE_DIR, Config.STATIC_DIR,
        ]:
            os.makedirs(d, exist_ok=True)

# ---- overrides ----
Config.USE_FACE_RECOG = False
Config.RELEVANT_CLASSES = set(Config.COCO_CLASSES)   # detect and draw all 80 classes
Config.DEFAULT_PRIORITY = 3
Config.OBSTACLE_PRIORITY.update({
    "knife": 9, "scissors": 7, "baseball bat": 7, "umbrella": 5,
    "skateboard": 5, "bird": 4, "bottle": 4, "cell phone": 4,
    "sports ball": 4, "laptop": 4, "bench": 3,
})


Config.ONNX_PATH = os.path.join(Config.MODEL_DIR, "yolov8n_256.onnx")
Config.MODEL_INPUT_SIZE = 256

# ---- navigation aid for visually impaired users ----
# Only these classes become alerts / spoken warnings. Higher = more important to avoid.
# Things you can walk into or trip over; small tabletop items (phone, laptop, cup...)
# are still detected and drawn but are not announced.
Config.OBSTACLE_PRIORITY = {
    # moving / people / animals
    "person": 10, "bicycle": 9, "motorcycle": 9, "car": 9, "bus": 9, "truck": 9,
    "dog": 8, "cat": 6,
    # furniture and fixed obstacles
    "chair": 8, "dining table": 8, "bench": 7, "couch": 7, "bed": 6,
    "potted plant": 6, "toilet": 6, "refrigerator": 6, "sink": 5, "tv": 5,
    "fire hydrant": 8, "parking meter": 7,
    # trip hazards on the floor
    "suitcase": 8, "backpack": 7, "handbag": 6, "skateboard": 7, "sports ball": 6,
    "umbrella": 5,
    # sharp / dangerous
    "knife": 9, "scissors": 7,
    # signals worth knowing about
    "traffic light": 6, "stop sign": 6,
}
Config.AUDIO_REPEAT = 6.0   # s before repeating the same object in the same direction

# Teacher: 320 px YOLOv8n. It only runs when the student asks (~0.5-3 times/s), so the
# extra cost over the 256 px model is small, and it finds furniture (e.g. beds) far better.
Config.ONNX_PATH = os.path.join(Config.MODEL_DIR, "yolov8n.onnx")
Config.MODEL_INPUT_SIZE = 320
# Large obstacles the small model is often unsure about: accept them at lower confidence.
# Everything else (people included) keeps CONFIDENCE_THRESHOLD (0.45).
Config.CLASS_CONF = {n: 0.30 for n in (
    "bed", "couch", "chair", "dining table", "bench", "potted plant", "toilet",
    "refrigerator", "sink", "tv", "suitcase", "backpack", "fire hydrant",
)}

# ---- offline distillation (teacher/ and student/ scripts, run on a laptop, not the board) ----
# A big YOLOv8m labels recorded board frames; YOLOv8n is trained on those labels and
# exported to ONNX. Not to be confused with the runtime cascade (student_model.py /
# teacher_model.py), whose "teacher" is the ONNX model in ONNX_PATH.
Config.DISTILL_TEACHER_WEIGHTS = os.environ.get("DISTILL_TEACHER", "yolov8m.pt")
Config.DISTILL_TEACHER_IMGSZ = 640
Config.DISTILL_TEACHER_CONF = 0.25
Config.DISTILL_STUDENT_BASE = "yolov8n.pt"
Config.DISTILL_STUDENT_ONNX = os.path.join(Config.MODEL_DIR, "yolov8n_distilled.onnx")
Config.DISTILL_DIR = os.path.join(Config.BASE_DIR, "data", "distill")
Config.RUNS_DIR = os.path.join(Config.BASE_DIR, "runs")
# Try a different detector ONNX without editing code, e.g. the distilled student:
#   MODEL_ONNX=models/yolov8n_distilled.onnx python3 main.py
if os.environ.get("MODEL_ONNX"):
    Config.ONNX_PATH = os.path.abspath(os.environ["MODEL_ONNX"])
