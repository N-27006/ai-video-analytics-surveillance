"""
Central configuration for the Border Surveillance system.
Edit this file to change source, thresholds, and restricted zones
without touching the pipeline code.
"""

import os

# ---------------------------------------------------------------------------
# VIDEO SOURCE
# ---------------------------------------------------------------------------
# "webcam"  -> use a local webcam for live demo
# "file"    -> use a recorded video for development/testing
# "rtsp"    -> connect to a real CCTV/IP camera stream
SOURCE_TYPE = "file"

# Used when SOURCE_TYPE == "webcam" (device index, usually 0)
WEBCAM_INDEX = 0

# Used when SOURCE_TYPE == "file"
VIDEO_FILE_PATH = "sample_videos/demo.mp4"

# Used when SOURCE_TYPE == "rtsp"
RTSP_URL = "rtsp://username:password@camera-ip:554/stream1"

# Detection runs on a resized frame to reduce inference time.
DETECTION_FRAME_WIDTH = int(os.getenv("DETECTION_FRAME_WIDTH", "640"))
DETECT_EVERY_N_FRAMES = 3

# ---------------------------------------------------------------------------
# DETECTION MODEL
# ---------------------------------------------------------------------------
# Any ultralytics YOLO weights file. "yolov8n.pt" is the smallest/fastest,
# good for a live demo on a laptop CPU. Swap to yolov8s.pt/yolov8m.pt for
# better accuracy if you have a GPU.
YOLO_MODEL_PATH = "yolov8n.pt"

# Only these COCO class names are relevant for border surveillance.
# (Full COCO list has 80 classes; we only care about people & vehicles.)
RELEVANT_CLASSES = {"person", "car", "truck", "bus", "motorcycle", "bicycle"}

# Minimum detection confidence to keep a box
CONFIDENCE_THRESHOLD = 0.4

# ---------------------------------------------------------------------------
# TRACKING
# ---------------------------------------------------------------------------
# ultralytics built-in tracker config: "bytetrack.yaml" or "botsort.yaml"
TRACKER_CONFIG = "bytetrack.yaml"

# ---------------------------------------------------------------------------
# BEHAVIOR ANALYSIS THRESHOLDS
# ---------------------------------------------------------------------------
# Seconds a track must remain inside a restricted zone before it's
# flagged as "loitering"
LOITERING_SECONDS = 8.0

# Pixel-distance-per-second above which movement is classified as "running"
# (tune this after checking real footage resolution/frame-rate)
RUNNING_SPEED_THRESHOLD = 150.0

# How many past positions to keep per track for speed/direction calculation
TRACK_HISTORY_LENGTH = 30

# Hour range (24h clock) treated as "night" for the night-movement flag
NIGHT_START_HOUR = 19  # 7 PM
NIGHT_END_HOUR = 6     # 6 AM
NIGHT_MODE_OVERRIDE: bool | None = False

# Minimum center-point displacement between frames to count as movement.
NIGHT_MOVEMENT_THRESHOLD = 5.0

# ---------------------------------------------------------------------------
# RESTRICTED ZONES
# ---------------------------------------------------------------------------
# Polygon coordinates use a 1920x1080 reference frame and are scaled to
# the resized detection frame.
ZONE_REFERENCE_WIDTH = 1920
ZONE_REFERENCE_HEIGHT = 1080
RESTRICTED_ZONES = [
    {
        "name": "Restricted Zone",
        "polygon": [(450, 450), (900, 450), (900, 750), (450, 750)],
    }
]

# ---------------------------------------------------------------------------
# ALERTS
# ---------------------------------------------------------------------------
ALERTS_LOG_PATH = "logs/alerts.jsonl"
SNAPSHOTS_DIR = "snapshots"

# Don't re-fire the same alert type for the same track more than once
# within this cooldown window (seconds)
ALERT_COOLDOWN_SECONDS = 30.0

# ---------------------------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------------------------
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").strip().lower() in {
    "1", "true", "yes", "on",
}
