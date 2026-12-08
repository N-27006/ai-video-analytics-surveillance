"""
video_source.py

Wraps OpenCV's VideoCapture so the rest of the pipeline never needs to
care whether the frames are coming from a webcam, a recorded file, or
a real CCTV/IP camera over RTSP. Switching source is just a config
change (see config.py -> SOURCE_TYPE).
"""

import time
import logging

import cv2

import config

logger = logging.getLogger(__name__)


class VideoSourceError(RuntimeError):
    """Raised when the configured video source cannot be opened/read."""


class VideoSource:
    """
    Unified video source. Usage:

        source = VideoSource()
        for frame in source.frames():
            ...
        source.release()

    or as a context manager:

        with VideoSource() as source:
            for frame in source.frames():
                ...
    """

    def __init__(self, source_type: str | None = None):
        self.source_type = (source_type or config.SOURCE_TYPE).lower()
        self.capture: cv2.VideoCapture | None = None
        self._open()

    # -- setup ---------------------------------------------------------
    def _open(self) -> None:
        if self.source_type == "webcam":
            target = config.WEBCAM_INDEX
        elif self.source_type == "file":
            target = config.VIDEO_FILE_PATH
        elif self.source_type == "rtsp":
            target = config.RTSP_URL
        else:
            raise VideoSourceError(
                f"Unknown SOURCE_TYPE '{self.source_type}'. "
                "Use 'webcam', 'file', or 'rtsp'."
            )

        logger.info("Opening video source: %s (%s)", target, self.source_type)
        self.capture = cv2.VideoCapture(target)

        # RTSP streams benefit from a small buffer to reduce latency.
        if self.source_type == "rtsp":
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.capture.isOpened():
            raise VideoSourceError(
                f"Could not open video source '{target}' "
                f"(type={self.source_type}). Check the path/URL/device index."
            )

    # -- reading ---------------------------------------------------------
    def frames(self, retry_on_failure: bool = True, retry_delay: float = 2.0):
        """
        Generator that yields frames (numpy arrays) one at a time.

        For RTSP sources, a dropped connection will attempt to
        reconnect automatically instead of killing the pipeline,
        since real network camera streams do occasionally hiccup.
        """
        while True:
            ok, frame = self.capture.read()

            if ok:
                yield frame
                continue

            # Read failed.
            if self.source_type == "file":
                logger.info("End of video file reached; restarting.")
                if self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    ok, frame = self.capture.read()
                    if ok:
                        yield frame
                        continue
                raise VideoSourceError("Could not rewind and read the video file.")

            if not retry_on_failure:
                logger.warning("Frame read failed and retry disabled. Stopping.")
                return

            logger.warning(
                "Frame read failed on %s source. Reconnecting in %.1fs...",
                self.source_type,
                retry_delay,
            )
            self.release()
            time.sleep(retry_delay)
            self._open()

    def get_fps(self) -> float:
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        # Some RTSP/webcam sources report 0 or nonsense; fall back sanely.
        return fps if fps and fps > 1 else 25.0

    def get_resolution(self) -> tuple[int, int]:
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    # -- teardown ---------------------------------------------------------
    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
