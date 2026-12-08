"""
schemas.py

Shared, dependency-free data types used across the pipeline.
Kept separate from detector.py so that behavior.py, alerts.py, and
their tests don't need to import ultralytics/YOLO just to use the
Detection type.
"""

from dataclasses import dataclass


@dataclass
class Detection:
    """A single tracked detection in one frame."""
    track_id: int
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2
