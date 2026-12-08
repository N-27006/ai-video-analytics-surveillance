"""
alerts.py

Turns a BehaviorEvent into a persisted Alert: saves a snapshot image
as evidence, appends a JSON line to the alerts log, and keeps a
bounded in-memory list the Flask dashboard can poll.
"""

from dataclasses import dataclass, asdict
from collections import deque
import json
import os
import time
import uuid
import logging

import cv2

import config
from behavior import BehaviorEvent

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    id: str
    timestamp: float
    timestamp_readable: str
    track_id: int
    class_name: str
    event_type: str
    description: str
    zone_name: str | None
    severity: str
    snapshot_path: str | None

    def to_dict(self) -> dict:
        return asdict(self)


class AlertManager:
    def __init__(self, max_in_memory: int = 50):
        self.recent_alerts: deque[Alert] = deque(maxlen=min(max_in_memory, 50))
        os.makedirs(config.SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(config.ALERTS_LOG_PATH) or ".", exist_ok=True)

    def raise_alert(self, event: BehaviorEvent, frame=None) -> Alert:
        now = time.time()
        alert_id = uuid.uuid4().hex[:12]

        snapshot_path = None
        if frame is not None:
            snapshot_path = os.path.join(
                config.SNAPSHOTS_DIR, f"{alert_id}.jpg"
            )
            try:
                cv2.imwrite(snapshot_path, frame)
            except Exception:
                logger.exception("Failed to save snapshot for alert %s", alert_id)
                snapshot_path = None

        alert = Alert(
            id=alert_id,
            timestamp=now,
            timestamp_readable=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            track_id=event.track_id,
            class_name=event.class_name,
            event_type=event.event_type,
            description=event.description,
            zone_name=event.zone_name,
            severity=event.severity,
            snapshot_path=snapshot_path,
        )

        self.recent_alerts.append(alert)
        self._append_log(alert)
        logger.info("ALERT [%s] %s", alert.severity.upper(), alert.description)
        return alert

    def _append_log(self, alert: Alert) -> None:
        try:
            with open(config.ALERTS_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(alert.to_dict()) + "\n")
        except Exception:
            logger.exception("Failed to write alert to log file")

    def get_recent(self, limit: int = 50) -> list[dict]:
        items = list(self.recent_alerts)[-limit:]
        items.reverse()  # newest first
        return [a.to_dict() for a in items]

    def stats(self) -> dict:
        alerts = list(self.recent_alerts)
        return {
            "total_alerts": len(alerts),
            "by_severity": {
                sev: sum(1 for a in alerts if a.severity == sev)
                for sev in ("high", "medium", "low")
            },
            "by_type": {
                etype: sum(1 for a in alerts if a.event_type == etype)
                for etype in {a.event_type for a in alerts}
            },
        }
