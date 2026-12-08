"""
detector.py

Wraps Ultralytics YOLO for detection + built-in ByteTrack/BoT-SORT
tracking, and returns a clean, framework-agnostic list of detections
so the rest of the pipeline doesn't need to know anything about
Ultralytics' internal result objects.
"""

import logging

import torch
from ultralytics import YOLO

import config
from schemas import Detection

logger = logging.getLogger(__name__)


class Detector:
    """
    Loads a YOLO model once and runs detection + tracking per frame.
    """

    def __init__(self, model_path: str | None = None):
        torch.set_num_threads(1)
        self.model = YOLO(model_path or config.YOLO_MODEL_PATH)
        self.class_names = self.model.names  # {id: name}
        logger.info("Loaded YOLO model with classes: %s", self.class_names)

    def track(self, frame) -> list[Detection]:
        """
        Run detection + tracking on a single frame.
        Returns a list of Detection objects for relevant classes only,
        filtered by the confidence threshold in config.py.
        """
        results = self.model.track(
            frame,
            persist=True,
            tracker=config.TRACKER_CONFIG,
            conf=config.CONFIDENCE_THRESHOLD,
            imgsz=320,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            # No tracked objects this frame (e.g. nothing detected yet,
            # or tracker hasn't assigned IDs).
            return detections

        ids = boxes.id.int().tolist()
        classes = boxes.cls.int().tolist()
        confs = boxes.conf.tolist()
        xyxy = boxes.xyxy.tolist()

        for track_id, cls_id, conf, (x1, y1, x2, y2) in zip(
            ids, classes, confs, xyxy
        ):
            class_name = self.class_names.get(cls_id, str(cls_id))
            if class_name not in config.RELEVANT_CLASSES:
                continue

            detections.append(
                Detection(
                    track_id=track_id,
                    class_name=class_name,
                    confidence=float(conf),
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                )
            )

        return detections
