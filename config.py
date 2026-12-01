import os
from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent


def load_env(env_path: Path):
    """Load environment variables from a .env file without external dependencies."""
    if not env_path.is_file():
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = val


# Load .env file automatically if present
load_env(BASE_DIR / ".env")

# Camera connection credentials
RTSP_USERNAME = os.getenv("RTSP_USERNAME", "")
RTSP_PASSWORD = os.getenv("RTSP_PASSWORD", "")
RTSP_IP = os.getenv("RTSP_IP", "127.0.0.1")
RTSP_PORT = os.getenv("RTSP_PORT", "554")
RTSP_PATH = os.getenv("RTSP_PATH", "/")


def build_rtsp_url() -> str:
    """Build or retrieve the RTSP connection URL."""
    custom_url = os.getenv("RTSP_URL")
    if custom_url:
        return custom_url

    path = RTSP_PATH if RTSP_PATH.startswith("/") else f"/{RTSP_PATH}"
    if RTSP_USERNAME and RTSP_PASSWORD:
        return f"rtsp://{RTSP_USERNAME}:{RTSP_PASSWORD}@{RTSP_IP}:{RTSP_PORT}{path}"
    return f"rtsp://{RTSP_IP}:{RTSP_PORT}{path}"


RTSP_URL = build_rtsp_url()

# Target vehicle categories
TARGET_VEHICLE_NAMES = ["car", "motorcycle", "bus", "truck", "tuk-tuk"]
# Legacy COCO fallback IDs: 2: car, 3: motorcycle, 5: bus, 7: truck
VEHICLE_CLASSES = [2, 3, 5, 7]


def get_vehicle_class_ids(model) -> list:
    """
    Dynamically extract target vehicle class indices based on model.names.
    Handles standard COCO-80 models (classes [2, 3, 5, 7]) as well as
    fine-tuned custom models (e.g. 4 classes [0, 1, 2, 3]).
    """
    if not hasattr(model, "names") or not model.names:
        return VEHICLE_CLASSES

    target_set = {n.lower() for n in TARGET_VEHICLE_NAMES}
    matched = [
        int(idx)
        for idx, name in model.names.items()
        if str(name).lower() in target_set
    ]
    return matched if matched else list(model.names.keys())


# Detection & Tracking parameters
BASE_PRETRAINED_MODEL = os.getenv(
    "BASE_PRETRAINED_MODEL",
    str(BASE_DIR / "yolov8n.pt") if (BASE_DIR / "yolov8n.pt").is_file() else "yolov8n.pt",
)
LATEST_MODEL_PATH = BASE_DIR / "models" / "yolov8_traffic_latest.pt"
DEFAULT_MODEL = str(LATEST_MODEL_PATH) if LATEST_MODEL_PATH.is_file() else BASE_PRETRAINED_MODEL

# Prefer the latest deployed model if available, unless explicitly overridden with a non-default model in .env
env_model = os.getenv("MODEL_NAME")
if not env_model or (env_model == "yolov8n.pt" and LATEST_MODEL_PATH.is_file()):
    MODEL_NAME = DEFAULT_MODEL
else:
    MODEL_NAME = env_model

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.35"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.70"))
IOMIN_THRESHOLD = float(os.getenv("IOMIN_THRESHOLD", "0.65"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "640"))
COUNTING_LINE_POSITION = float(os.getenv("COUNTING_LINE_POSITION", "0.5"))
LINE_START_X = float(os.getenv("LINE_START_X", "0.0"))
LINE_END_X = float(os.getenv("LINE_END_X", "1.0"))
TRIGGER_ANCHOR = os.getenv("TRIGGER_ANCHOR", "bottom_center")
MIN_CROSSING_THRESHOLD = int(os.getenv("MIN_CROSSING_THRESHOLD", "2"))
CAMERA_PROFILES_PATH = BASE_DIR / "camera_profiles.json"


def resolve_x_coord(value: float, frame_width: int) -> int:
    """
    Resolve horizontal coordinate from normalized ratio (0.0..1.0) or absolute pixels (>1.0).
    """
    val = float(value)
    if 0.0 <= val <= 1.0:
        return int(round(frame_width * val))
    return max(0, min(frame_width, int(round(val))))


def load_source_profile(source: str, profile_name: str = None) -> tuple[dict, str]:
    """
    Load per-video / per-RTSP-endpoint configuration from camera_profiles.json.
    Matching order:
      1. Explicit profile_name (--profile)
      2. Exact match against source string
      3. Basename match (e.g. 'EU.mp4' matches 'sample_video/EU.mp4')
      4. Substring match against source/endpoint URL (longest key wins)
      5. 'default' profile fallback
    Returns (merged_settings_dict, matched_profile_name).
    """
    import json

    base_settings = {
        "line_position": COUNTING_LINE_POSITION,
        "line_start_x": LINE_START_X,
        "line_end_x": LINE_END_X,
        "trigger_anchor": TRIGGER_ANCHOR,
        "min_crossing_threshold": MIN_CROSSING_THRESHOLD,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "iou_threshold": IOU_THRESHOLD,
        "iomin_threshold": IOMIN_THRESHOLD,
        "one_way_down": False,
    }

    if not CAMERA_PROFILES_PATH.is_file():
        return base_settings, "default"

    try:
        with open(CAMERA_PROFILES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Warning: Failed to parse {CAMERA_PROFILES_PATH.name}: {e}")
        return base_settings, "default"

    merged = dict(base_settings)
    if isinstance(data.get("default"), dict):
        merged.update(data["default"])

    sources_map = data.get("sources", {})
    if not isinstance(sources_map, dict):
        return merged, "default"

    matched_key = None
    if profile_name and profile_name in sources_map:
        matched_key = profile_name
    elif source:
        src_str = str(source)
        src_name = Path(src_str).name
        if src_str in sources_map:
            matched_key = src_str
        elif src_name in sources_map:
            matched_key = src_name
        else:
            # Longest substring match for RTSP endpoints or partial paths
            candidates = [k for k in sources_map.keys() if k and k in src_str]
            if candidates:
                matched_key = max(candidates, key=len)

    if matched_key and isinstance(sources_map.get(matched_key), dict):
        merged.update(sources_map[matched_key])
        return merged, matched_key

    return merged, "default"

# Candidate Detector / Active Learning parameters
CANDIDATES_DIR = BASE_DIR / "candidates"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
CVAT_EXPORTS_DIR = BASE_DIR / "cvat_exports"
LOW_CONF_MIN = float(os.getenv("LOW_CONF_MIN", "0.20"))
LOW_CONF_MAX = float(os.getenv("LOW_CONF_MAX", "0.38"))
TRACK_LOSS_MIN_FRAMES = int(os.getenv("TRACK_LOSS_MIN_FRAMES", "5"))
SNAPSHOT_COOLDOWN_FRAMES = int(os.getenv("SNAPSHOT_COOLDOWN_FRAMES", "30"))
BORDER_MARGIN_PIXELS = int(os.getenv("BORDER_MARGIN_PIXELS", "35"))

# Deduplication & Quality Filtering parameters
MAX_CANDIDATES_PER_RUN = int(os.getenv("MAX_CANDIDATES_PER_RUN", "150"))
GLOBAL_COOLDOWN_FRAMES = int(os.getenv("GLOBAL_COOLDOWN_FRAMES", "90"))
MIN_BLUR_SCORE = float(os.getenv("MIN_BLUR_SCORE", "80.0"))
MIN_BRIGHTNESS = float(os.getenv("MIN_BRIGHTNESS", "35.0"))
MAX_BRIGHTNESS = float(os.getenv("MAX_BRIGHTNESS", "225.0"))
HASH_SIMILARITY_MAX_DIFF = int(os.getenv("HASH_SIMILARITY_MAX_DIFF", "8"))

# CVAT Annotation Server Configuration
CVAT_URL = os.getenv("CVAT_URL", "http://localhost:8080").rstrip("/")
CVAT_USERNAME = os.getenv("CVAT_USERNAME", "")
CVAT_PASSWORD = os.getenv("CVAT_PASSWORD", "")
