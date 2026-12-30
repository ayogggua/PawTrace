# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-3ec3c404c09b79df
"""Associate slow, timestamped identity decisions with uninterrupted YOLO observations.

A trail is for rendering only. It never assigns a profile to a prediction or an event.
"""

import threading
from dataclasses import dataclass


@dataclass(eq=False)
class Trail:
    species: str
    number: int
    texture: object
    decision: float = -1
    label: str | None = None
    confirmed_at: float = -1


@dataclass(frozen=True)
class Spot:
    trail: Trail
    box: list
    texture: object
    safe: bool


def _overlap(a, b):
    from petbot_edge.runners.animal_detect import box_iou

    return box_iou(a, b)


def _texture(frame, box):
    from petbot_edge.runners.identity_views import coat_texture

    x, y, right, bottom = map(round, box)
    crop = frame[max(0, y) : bottom, max(0, x) : right]
    if min(crop.shape[:2]) < 64:
        return None
    return coat_texture(crop)


def _assignment(spots, entries):
    """Mutual, same-species matches in this exact frame only. No sole-animal fallback."""
    from petbot_edge.runners.pet_identity_fusion import (
        _MIN_MATCH_IOU,
        _MIN_MATCH_MARGIN,
    )

    pairs = []
    for i, (species, box) in enumerate(entries):
        for j, spot in enumerate(spots):
            if not spot.safe or spot.trail.species != species:
                continue
            score = _overlap(box, spot.box)
            if score >= _MIN_MATCH_IOU:
                pairs.append((score, i, j))
    return {
        i: spots[j]
        for score, i, j in pairs
        if all(score - other >= _MIN_MATCH_MARGIN for other, a, b in pairs if (i == a) != (j == b))
    }


class BoxTracks:
    """Single producer for fast detections. Snapshots contain geometry and texture, never images."""

    def __init__(self):
        from petbot_edge.runners.yolo_track_fusion import YoloPetTrackFusion

        self.fusion = YoloPetTrackFusion()
        self.lock = threading.Lock()
        self.frames = {}
        self.latest = (-1, ())
        self.interrupted = -1
        self.signature = self.light = None

    def observe(self, frame, stamp, detections, signature):
        from petbot_edge.runners.cat_identity_v2 import detect_light
        from petbot_edge.runners.gemini_live import _same_scene
        from petbot_edge.schema import SubjectPrediction

        last, previous = self.latest
        light = detect_light(frame)
        cut = self.signature is not None and (
            not 0 < stamp - last <= 1.5
            or light != self.light
            or not _same_scene(self.signature, signature)
        )
        self.signature, self.light = signature, light
        if cut or not detections:
            self.fusion.reset()
            previous = ()
        raw = [
            SubjectPrediction(
                bbox_xyxy=det.xyxy[0].tolist(),
                score=float(det.conf),
                keypoints=[],
                category="cat" if int(det.cls) == 15 else "dog",
            )
            for det in detections
        ]
        pets = self.fusion.observe_yolo(stamp, 640, 480, raw).subjects
        spots = []
        for pet in pets:
            box = pet.bbox_xyxy
            texture = _texture(frame, box)
            # The platform may recover a lone ID after loss or a change of species.
            # A display name requires uninterrupted, unambiguous visual support as well.
            near = [s for s in previous if _overlap(box, s.box) >= 0.20]
            safe = (
                texture is not None
                and all(
                    _overlap(d.bbox_xyxy, box) < 0.20
                    or (d.category == pet.category and _overlap(d.bbox_xyxy, box) >= 0.85)
                    for d in raw
                )
                and any(d.category == pet.category and d.bbox_xyxy == box for d in raw)
                and not any(p is not pet and _overlap(box, p.bbox_xyxy) >= 0.20 for p in pets)
            )
            old = near[0] if len(near) == 1 else None
            if (
                safe
                and old
                and old.safe
                and old.trail.species == pet.category
                and old.trail.number == pet.track_id
                and _overlap(box, old.box) >= 0.35
                and not any(p is not pet and _overlap(old.box, p.bbox_xyxy) >= 0.20 for p in pets)
                and old.texture @ texture >= 0.86
                and old.trail.texture @ texture >= 0.86
            ):
                trail = old.trail
            else:
                trail = Trail(pet.category, pet.track_id, texture)
            spots.append(Spot(trail, box, texture, safe))
        with self.lock:
            self.latest = stamp, tuple(spots)
            self.frames[stamp] = self.latest[1]
            while len(self.frames) > 320:
                self.frames.pop(next(iter(self.frames)))
        # Preserve the detector's original species for the identity and behavior pipelines.
        return cut, [(d.category, d.bbox_xyxy) for d in raw]

    def interrupt(self, stamp):
        """An empty or invalid model reply invalidates older in-flight bindings."""
        with self.lock:
            self.interrupted = max(self.interrupted, stamp)
            for spot in self.latest[1]:
                if spot.trail.decision <= self.interrupted:
                    spot.trail.label = None

    def identify(self, stamp, species, decisions):
        """Only a direct, same-frame decision can bind a name. A rejection cancels it."""
        with self.lock:
            if stamp <= self.interrupted:
                return
            spots = self.frames.get(stamp, ())
            matches = _assignment(spots, [(sp, box) for sp, box, _, _ in decisions])
            matched = {spot.trail: decisions[i][2:] for i, spot in matches.items()}
            for spot in spots:
                trail = spot.trail
                if trail.species not in species or stamp <= trail.decision:
                    continue
                trail.decision = stamp
                name, evidence = matched.get(trail, (None, None))
                if name and evidence in (None, "direct"):
                    trail.label = name
                    trail.confirmed_at = stamp
                elif not name or name != trail.label:
                    trail.label = None

    def attach(self, cards):
        if not cards:
            return
        with self.lock:
            spots = self.frames.get(cards[0]["stamp"], ())
            matches = _assignment(spots, [(c["species"], c["box"]) for c in cards])
            for i, spot in matches.items():
                card = cards[i]
                card["trail"] = spot.trail
                # A face crop and a behavior region can each match the same whole-body
                # box without overlapping each other. Show that link only in the UI.
                if (
                    card.get("reason") == "position"
                    and spot.trail.confirmed_at == card["stamp"]
                    and not card.get("name")
                    and spot.trail.label
                ):
                    card["following"] = spot.trail.label

    def live(self, now):
        stamp, spots = self.latest
        return spots if 0 <= now - stamp <= 1.5 else ()

    def following(self, card, now):
        """Return an optional UI hint. A V2 rejection always wins over a continuous box."""
        trail = card.get("trail")
        if not trail or not card.get("pending") or not any(s.trail is trail for s in self.live(now)):
            return None
        with self.lock:
            if trail.label and trail.confirmed_at <= card["stamp"]:
                return trail.label
        return None

    def active(self, card, now):
        trail = card.get("trail")
        if not trail or not any(s.trail is trail for s in self.live(now)):
            return False
        name = card.get("following") or card.get("name")
        return (
            not name
            or name == trail.label
            or (bool(card.get("name")) and trail.decision <= card["stamp"] and not trail.label)
        )
