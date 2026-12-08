"""
app.py

Flask app for the border surveillance dashboard.

Pipeline per frame:
    VideoSource -> Detector (YOLO + ByteTrack) -> BehaviorAnalyzer
    -> AlertManager -> annotated frame streamed to browser + alerts API

Run with:
    python app.py

Then open http://localhost:5000 in a browser.
"""

import logging
import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template

import config
from video_source import VideoSource, VideoSourceError
from detector import Detector
from behavior import BehaviorAnalyzer
from alerts import AlertManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app")

app = Flask(__name__)

# --- Shared pipeline state -----------------------------------------------
alert_manager = AlertManager()

_latest_frame_lock = threading.Lock()
_latest_frame = None          # most recent annotated JPEG bytes
_pipeline_status = {"running": False, "error": None, "frames_processed": 0}


def scale_zones(frame_width, frame_height):
    scale_x = frame_width / config.ZONE_REFERENCE_WIDTH
    scale_y = frame_height / config.ZONE_REFERENCE_HEIGHT
    return [
        {
            **zone,
            "polygon": [
                (round(x * scale_x), round(y * scale_y))
                for x, y in zone["polygon"]
            ],
        }
        for zone in config.RESTRICTED_ZONES
    ]


def draw_zones(frame, zones):
    """Overlay restricted zone polygons for the demo/judges to see."""
    import numpy as np

    overlay = frame.copy()
    for zone in zones:
        pts = np.array(zone["polygon"], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color=(0, 0, 255))

    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

    for zone in zones:
        pts = np.array(zone["polygon"], dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
        x, y = zone["polygon"][0]
        cv2.putText(
            frame, zone["name"], (x, max(y - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
        )
    return frame


def draw_detections(frame, detections):
    for det in detections:
        color = (0, 255, 0)
        cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        label = f"{det.class_name} #{det.track_id} {det.confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        text_y = max(det.y1 - 8, text_height + baseline)
        cv2.rectangle(
            frame,
            (det.x1, text_y - text_height - baseline),
            (det.x1 + text_width, text_y + baseline),
            color,
            thickness=cv2.FILLED,
        )
        cv2.putText(
            frame, label, (det.x1, text_y), font, font_scale, (0, 0, 0), thickness,
        )
    return frame


def pipeline_loop():
    """
    Background thread: continuously reads frames, runs detection +
    tracking + behavior analysis, raises alerts, and updates the
    latest annotated frame for the MJPEG stream.
    """
    global _latest_frame

    _pipeline_status["running"] = True
    _pipeline_status["error"] = None

    try:
        detector = Detector()
    except Exception as exc:
        logger.exception("Failed to load YOLO model")
        _pipeline_status["running"] = False
        _pipeline_status["error"] = f"Model load failed: {exc}"
        return

    try:
        source = VideoSource()
    except VideoSourceError as exc:
        logger.exception("Failed to open video source")
        _pipeline_status["running"] = False
        _pipeline_status["error"] = f"Video source failed: {exc}"
        return

    logger.info(
        "Pipeline started. Source=%s Resolution=%s FPS=%.1f",
        config.SOURCE_TYPE, source.get_resolution(), source.get_fps(),
    )

    behavior_analyzer = None
    last_detections = []
    try:
        for frame_index, frame in enumerate(source.frames()):
            frame_started_at = time.monotonic()
            frame_height, frame_width = frame.shape[:2]
            resized_height = max(
                1,
                round(frame_height * config.DETECTION_FRAME_WIDTH / frame_width),
            )
            interpolation = (
                cv2.INTER_AREA
                if frame_width > config.DETECTION_FRAME_WIDTH
                else cv2.INTER_LINEAR
            )
            resized_frame = cv2.resize(
                frame,
                (config.DETECTION_FRAME_WIDTH, resized_height),
                interpolation=interpolation,
            )
            zones = scale_zones(*resized_frame.shape[1::-1])
            if behavior_analyzer is None:
                behavior_analyzer = BehaviorAnalyzer(zones=zones)
            else:
                behavior_analyzer.zones = zones

            if frame_index % config.DETECT_EVERY_N_FRAMES == 0:
                detections = detector.track(resized_frame)
            else:
                detections = last_detections
            last_detections = detections
            events = behavior_analyzer.process(detections)

            for event in events:
                alert_manager.raise_alert(event, frame=frame)

            annotated = draw_zones(resized_frame.copy(), zones)
            annotated = draw_detections(annotated, detections)

            ok, buffer = cv2.imencode(".jpg", annotated)
            if ok:
                with _latest_frame_lock:
                    _latest_frame = buffer.tobytes()

            _pipeline_status["frames_processed"] += 1
            time.sleep(max(0.0, 0.1 - (time.monotonic() - frame_started_at)))

    except Exception:
        logger.exception("Pipeline crashed")
        _pipeline_status["error"] = "Pipeline crashed - check server logs."
    finally:
        source.release()
        _pipeline_status["running"] = False


def mjpeg_generator():
    """Yields the latest annotated frame as an MJPEG multipart stream."""
    while True:
        with _latest_frame_lock:
            frame_bytes = _latest_frame
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)  # ~30 fps cap on the stream itself


# --- Routes ----------------------------------------------------------------

@app.route("/")
def dashboard():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        mjpeg_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/alerts")
def api_alerts():
    return jsonify(alert_manager.get_recent(limit=50))


@app.route("/api/stats")
def api_stats():
    stats = alert_manager.stats()
    stats["pipeline"] = _pipeline_status
    return jsonify(stats)


if __name__ == "__main__":
    worker = threading.Thread(target=pipeline_loop, daemon=True)
    worker.start()

    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        use_reloader=False,  # avoid starting the pipeline thread twice
    )
