# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-61e1bb87238847d2
"""Opt-in, bounded on-device evidence for attributed pet events."""

import base64
import json
import os
import re
import shutil
import tempfile
import time
from datetime import datetime, timedelta, timezone
from threading import RLock

ZONE = timezone(timedelta(hours=8))
MAX_ROWS = 192
RETAIN_SECONDS = 7 * 86400
FINISHED = {"completed", "interrupted"}
LOCK = RLock()


def wall_time(start):
    return datetime.fromtimestamp(start, ZONE)


def still(frame, box):
    import cv2

    x, y, x2, y2 = map(round, box)
    crop = frame[max(0, y) : min(480, y2), max(0, x) : min(640, x2)]
    if not crop.size:
        return None
    h, w = crop.shape[:2]
    r = min(1.0, 264 / w, 192 / h)
    small = cv2.resize(crop, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.b64encode(encoded).decode("ascii") if ok and encoded.size <= 49152 else None


class Journal:
    def __init__(self, folder):
        self.path = folder / "private" / "events"
        self.rows = {}
        self.error = False
        self._load()

    def _load(self):
        with LOCK:
            if self.path.is_symlink() or self.path.parent.is_symlink():
                self.error = True
                return
            if not self.path.is_dir():
                return
            try:
                for file in self.path.glob("*.json"):
                    if not re.fullmatch("[0-9a-f]{32}", file.stem) or file.is_symlink():
                        continue
                    if file.stat().st_size > 256 * 1024:
                        continue
                    try:
                        # Pictures can take up most of each record. Only read them for detail views.
                        with file.open("rb") as stream:
                            row = json.loads(stream.readline(8192))
                        if (
                            row["id"] != file.stem
                            or row["status"] not in FINISHED
                            or row["saved"] is not True
                            or not re.fullmatch("[0-9a-f]{24}", row["profile"])
                            or not isinstance(row["behavior"], str)
                            or not isinstance(row["evidence"], str)
                            or not isinstance(row["zone"], str)
                            or type(row["count"]) is not int
                            or row["count"] < 0
                            or not 0 <= row["duration"] <= 7 * 86400
                            or not 0 < row["start"] < 1e11
                        ):
                            continue
                        self.rows[file.stem] = row
                    except (ValueError, KeyError, TypeError, RecursionError):
                        continue
                self._expire()
            except OSError:
                self.error = True

    def _remove(self, key):
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise OSError("事件路径无效")
        (self.path / (key + ".json")).unlink(missing_ok=True)
        self.rows.pop(key, None)

    def _expire(self):
        earliest = time.time() - RETAIN_SECONDS
        saved = sorted((r for r in self.rows.values() if r.get("saved")), key=lambda r: -r["start"])
        for i, row in enumerate(saved):
            if i >= MAX_ROWS or row["start"] < earliest:
                self._remove(row["id"])

    def begin(self):
        with LOCK:
            self.rows = {k: r for k, r in self.rows.items() if r.get("saved")}
            try:
                self._expire()
            except OSError:
                self.error = True

    def forget(self, profile):
        with LOCK:
            for key, row in list(self.rows.items()):
                if row["profile"] == profile:
                    if row.get("saved"):
                        self._remove(key)
                    else:
                        self.rows.pop(key)

    def items(self, profile=None):
        with LOCK:
            cutoff = time.time() - RETAIN_SECONDS
            return sorted(
                (
                    r
                    for r in self.rows.values()
                    if r["start"] >= cutoff and (profile is None or r["profile"] == profile)
                ),
                key=lambda r: -r["start"],
            )

    def completed_today(self, profile):
        day = wall_time(time.time()).date()
        return [
            r
            for r in self.items(profile)
            if r["status"] == "completed" and wall_time(r["start"]).date() == day
        ]

    def today(self, profile):
        rows = self.completed_today(profile)
        return tuple(sum(r["behavior"] == label for r in rows) for label in ("drinking", "eating"))

    def pictures(self, row):
        if not row.get("saved"):
            return []
        with LOCK:
            path = self.path / (row["id"] + ".json")
            try:
                if (
                    self.path.is_symlink()
                    or self.path.parent.is_symlink()
                    or path.is_symlink()
                    or path.stat().st_size > 256 * 1024
                ):
                    return []
                lines = path.read_text().splitlines()
                return [base64.b64decode(x, validate=True) for x in lines[1:4]]
            except (OSError, ValueError):
                return []

    def _save(self, row, pictures):
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise OSError("事件路径无效")
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        self.path.mkdir(mode=0o700, exist_ok=True)
        if shutil.disk_usage(self.path).free < 256 * 1024**2:
            raise OSError("可用空间不足")
        path = self.path / (row["id"] + ".json")
        fd, tmp = tempfile.mkstemp(dir=self.path)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(dict(row, saved=True), ensure_ascii=False, allow_nan=False))
                for pic in pictures:
                    f.write("\n" + pic)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def update(self, event, profile, zone, pictures=None):
        key = event["id"]
        if not re.fullmatch("[0-9a-f]{32}", key):
            return
        with LOCK:
            if not profile:
                self.rows.pop(key, None)
                return
            observations = event.get("observations", ())
            row = {
                "id": key,
                "profile": profile["id"],
                "start": time.time() - time.monotonic() + event["start"],
                "duration": round(event["end"] - event["start"], 1),
                "status": event["status"],
                "behavior": event["behavior"],
                "zone": zone[0] if zone else "全景",
                "partial": event.get("partial", False),
                "evidence": " ".join(event["evidence"].split())[:140],
                "count": event.get("observation_count", len(observations)),
                "saved": False,
            }
            self.rows[key] = row
            if row["status"] in FINISHED and pictures is not None:
                try:
                    self._save(row, pictures)
                    row["saved"] = True
                    self._expire()
                except (OSError, ValueError):
                    self.error = True
            temporary = [k for k, v in self.rows.items() if not v.get("saved")]
            for old in temporary[:-64]:
                self.rows.pop(old)
