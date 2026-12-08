---
title: AI Video Analytics Surveillance
sdk: docker
app_port: 7860
---

# AI-Based Video Analytics for Surveillance

## Setup
```
pip install -r requirements.txt
```
(First run will auto-download `yolov8n.pt` weights via ultralytics.)

## Configure your source
Edit `config.py`:
- `SOURCE_TYPE = "webcam"` for live demo
- `SOURCE_TYPE = "file"` + `VIDEO_FILE_PATH` for recorded video testing
- `SOURCE_TYPE = "rtsp"` + `RTSP_URL` for real CCTV/IP camera

Also adjust `RESTRICTED_ZONES` polygon coordinates to match your footage.
The default restricted zone is defined on a 1920x1080 reference frame and
scaled to the 640-pixel-wide detection frame. Detection runs every third
frame, and the pipeline is capped at about 10 FPS. Override the detection width
with the `DETECTION_FRAME_WIDTH` environment variable. Set `NIGHT_MODE_OVERRIDE` to
`None` to use the system clock, `True` to force night, or `False` to force day.

To find zone coordinates, open a 1920x1080 frame from your camera and use this
small OpenCV click helper (clicks print `(x, y)` in the terminal):
```python
import cv2

frame = cv2.imread("frame.jpg")
window = "Click to print coordinates"
cv2.namedWindow(window)
cv2.setMouseCallback(
    window,
    lambda event, x, y, flags, _: print((x, y))
    if event == cv2.EVENT_LBUTTONDOWN else None,
)
cv2.imshow(window, frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
```
Save a frame as `frame.jpg` first. The zone coordinates in `config.py` use
this 1920x1080 reference and are scaled automatically for detection.

## Run
```
python app.py
```
Open http://localhost:5000

## Project structure
- `config.py`        — all tunables in one place
- `video_source.py`  — webcam/file/RTSP input, unified
- `detector.py`      — YOLOv8 detection + ByteTrack tracking (ultralytics)
- `behavior.py`      — the "intelligence" layer: zone intrusion, loitering,
                        running detection, night-time movement (pure Python,
                        no ML dependency — fast and explainable to judges)
- `alerts.py`        — snapshot capture + alert logging
- `app.py`           — Flask app: MJPEG video stream + alerts/stats API
- `templates/dashboard.html` — live dashboard UI

## What's tested vs. what needs your machine
Everything except the actual YOLO model inference has been executed and
verified (behavior logic, alert manager, Flask routes, full pipeline wiring
with a stubbed detector). YOLO inference itself needs `ultralytics`+`torch`
installed, which requires more disk space/GPU drivers than this build
sandbox has — run it once on your machine and it will work.

## Extending
- ANPR / face detection: add as new modules, call them inside the frame
  loop in `app.py::pipeline_loop`, similar to how `detector.track()` is used.
- Multi-camera: run one `VideoSource`+`Detector`+`BehaviorAnalyzer` per
  camera, and feed all `AlertManager.raise_alert()` calls into the same
  shared `AlertManager` so the dashboard shows one unified alert feed.
