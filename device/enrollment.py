# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-9fe6aa03a19b81e0
"""Common, single-pet capture format for the paired Mac and the offline terminal."""

import base64
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

FRAME_LIMIT = 512 * 1024
CLIP_LIMIT = 12 * 1024 * 1024
FAST_SECONDS = 6


class InvalidCapture(ValueError):
    pass


class MultipleCats(ValueError):
    pass


def check_frame(jpg):
    if not (
        4 <= len(jpg) <= FRAME_LIMIT and jpg.startswith(b"\xff\xd8\xff") and jpg.endswith(b"\xff\xd9")
    ):
        raise InvalidCapture()
    try:
        with Image.open(BytesIO(jpg), formats=["JPEG"]) as image:
            if image.size != (640, 480):
                raise InvalidCapture()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise InvalidCapture() from None


def limited_motion(views):
    """Advisory only. Check for a largely rigid view despite camera shifts and zoom."""
    import cv2

    if len(views) < 3:
        return False
    rigid = 0
    for a, b in zip(views[:-1], views[1:], strict=True):
        if cv2.absdiff(a, b).mean() < 2:
            rigid += 1
            continue
        prev = cv2.goodFeaturesToTrack(a, 100, 0.01, 5)
        if prev is None or len(prev) < 12:
            continue
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(a, b, prev, None, winSize=(17, 17), maxLevel=3)
        if nxt is None:
            continue
        keep = status.ravel() == 1
        if keep.sum() < max(12, 0.65 * len(prev)):
            continue
        _, inliers = cv2.estimateAffinePartial2D(prev[keep], nxt[keep], ransacReprojThreshold=2.0)
        if inliers is not None and inliers.mean() >= 0.90:
            rigid += 1
    return rigid >= 0.8 * (len(views) - 1)


def _rank_cat(frame, detectors, cfg):
    """Use the cheap detectors before running either transformer. Reject ambiguous footage."""
    from petbot_edge.runners.animal_detect import box_iou
    from petbot_edge.runners.animal_identity import _crop, _detect_cat_active_window, _quality

    window = _detect_cat_active_window(frame)
    if window:
        x, y, right, bottom = window
        frame = frame[y:bottom, x:right]
    face, pets = detectors
    best = 0.
    for detector, confidence, size, classes, bonus in (
        (pets, cfg["fallback_body_confidence"], cfg["fallback_body_image_size"], [15], 0.),
        (face, cfg["face_confidence"], cfg["face_image_size"], None, 1.),
    ):
        found = detector.predict(frame, conf=confidence, imgsz=size, classes=classes)[0].boxes
        if not found:
            continue
        box = found[0].xyxy[0].tolist()
        if any(box_iou(box, b.xyxy[0].tolist()) < cfg["intra_class_iou"] for b in found[1:]):
            raise MultipleCats()
        crop = _crop(frame, box)
        if min(crop.shape[:2]) >= (40 if bonus else 80):
            best = max(best, bonus + _quality(crop, float(found[0].conf)))
    return best


def portrait_view(frame):
    """Use only the marked 3:4 area, with no change to the subject's proportions."""
    import cv2
    import numpy as np

    canvas = np.zeros_like(frame)
    canvas[:, 140:500] = cv2.resize(frame[60:420, 185:455], (360, 480), interpolation=cv2.INTER_LINEAR)
    return canvas


def decode_clip(path, data, *, fast=None, progress=None, cancelled=None, selected=None, portrait=False):
    import cv2
    import numpy as np

    views = []
    detectors = None
    if fast:
        from edge import Detector

        detectors = (Detector(fast["face_model"], "detect"), Detector(fast["fallback_body_model"], "detect"))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1 if fast else 5, (640, 480))
    try:
        if not writer.isOpened():
            raise OSError("无法打开临时视频")
        count = offset = 0
        best, candidate, original = -1., None, None
        multiple = blocked = False
        while offset < len(data):
            if cancelled is not None and cancelled.is_set():
                return None
            n = int.from_bytes(data[offset : offset + 4], "big")
            offset += 4
            if count >= 50 or offset + n > len(data):
                raise InvalidCapture()
            jpg = data[offset : offset + n]
            offset += n
            check_frame(jpg)
            frame = cv2.imdecode(
                np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if frame is None or frame.shape != (480, 640, 3):
                raise InvalidCapture()
            if portrait:
                frame = portrait_view(frame)
            if count % 5 == 0:
                views.append(
                    cv2.resize(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                        (240, 180),
                        interpolation=cv2.INTER_AREA,
                    )
                )
            if fast:
                # Check start, middle and end of each second, retaining empty windows too.
                if count % 5 in (0, 2, 4):
                    try:
                        rank = _rank_cat(frame, detectors, fast)
                    except MultipleCats:
                        multiple = blocked = True
                        rank = 0.
                    if rank > best:
                        best, candidate, original = rank, frame, jpg
                if count % 5 == 4:
                    writer.write(candidate)
                    if selected is not None and not blocked:
                        selected.append((best, original))
                    best, candidate, original = -1., None, None
                    blocked = False
                    if progress:
                        progress(int(20 * offset / len(data)))
            else:
                writer.write(frame)
            count += 1
        if count != 50 and not (fast and count == FAST_SECONDS * 5):
            raise InvalidCapture()
        if multiple:
            raise MultipleCats()
    finally:
        writer.release()
    try:
        return limited_motion(views)
    except (AttributeError, cv2.error):
        return None


def _assisted(manager, stage, cfg, group, name, light, frames, assistant, cancelled):
    import v2_features

    meta, packet = v2_features.request(cfg, frames, light)
    done = threading.Event()
    result = []

    def submit():
        try:
            if cancelled is None or not cancelled.is_set():
                result.append(assistant.features(packet, cancelled=cancelled))
        except Exception as error:
            print("Feature service unavailable", type(error).__name__, flush=True)
        finally:
            done.set()

    threading.Thread(target=submit, daemon=True, name="feature-request").start()
    while not done.wait(.1):
        if cancelled is not None and cancelled.is_set():
            return {"status": "cancelled"}
    if cancelled is not None and cancelled.is_set():
        return {"status": "cancelled"}
    if not result:
        return None
    try:
        reply = result[0]
        samples = v2_features.validate(reply, meta)
        if samples is None:
            return {"status": reply["status"], "quality": {"v2": True, "rejection": "cat_quality"}}
        preview = v2_features.thumbnail(frames, samples)
    except (TypeError, AttributeError, KeyError, IndexError, ValueError, OverflowError):
        return None
    pet_id = manager._save(stage, group, name, samples, None, 1,
                           embedding_model_name=Path(cfg["embedding_model"]).name, species="cat_v2")
    return dict(status="completed", processed_frames=len(frames), preview=preview,
                results=[dict(status="created", pet_id=pet_id, valid_frames=reply["valid"],
                              sample_count=sum(map(len, samples.values())))])


def _similar(gallery, group, name, src, cfg):
    """Compare both local and returned samples against the original gallery on this device."""
    from petbot_edge.identity_archive import _load_category_samples, _v2_duplicate
    from petbot_edge.runners.cat_identity_v2 import load_v2_gallery

    banks = load_v2_gallery(gallery, group)
    for bank in banks.values():
        bank.pop(f"{group}/{name}", None)
    samples = {}
    for part in ("face", "bodies"):
        vectors, tags = _load_category_samples(src, src.resolve(), part)
        samples[part] = [dict(tag, feature=vec) for vec, tag in zip(vectors, tags, strict=True)]
    target, _, _ = _v2_duplicate(banks, samples, group, name, cfg["archive_merge_threshold"])
    return target


def enroll_clip(
    env,
    packet,
    manager_type,
    group,
    species_keys,
    progress=None,
    cancelled=None,
    *,
    profile_id=None,
    replace=False,
    review=False,
    photo=None,
    light="auto",
    photo_point=None,
    assistant=None,
    phase=None,
    portrait=False,
):
    """Stage the original archive algorithm, expose only an unambiguous new individual."""
    if len(packet) > CLIP_LIMIT:
        raise InvalidCapture()

    head, sep, clip = packet.partition(b"\n")
    if not sep or len(head) > 160:
        raise InvalidCapture()
    try:
        meta = json.loads(head)
        species, name = meta["species"], meta["name"]
        if (
            not isinstance(species, str)
            or species not in species_keys
            or not re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,8}", name)
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise InvalidCapture() from None
    backend = species_keys[species]
    v2 = backend == "cat_identity_v2"
    if portrait and (species != "dog" or not review or not profile_id):
        raise InvalidCapture()
    if assistant is not None and (not v2 or not review or photo is not None or not profile_id):
        raise InvalidCapture()
    if (photo is not None and (not v2 or clip or not 4 <= len(photo) <= FRAME_LIMIT)) or (
        not v2 and (light != "auto" or photo_point is not None)
    ):
        raise InvalidCapture()
    gallery = Path(env.backends[backend]["gallery_dir"]).resolve()
    if not gallery.is_relative_to(env.data.resolve()) or (gallery / group).is_symlink():
        raise ValueError("身份库不在本机项目下")
    dest = gallery / group / name
    if dest.is_symlink() or replace != dest.exists() or (replace and not review):
        return {"status": "duplicate"}
    if profile_id is not None:
        if not re.fullmatch("[0-9a-f]{24}", profile_id):
            raise InvalidCapture()
        if replace and (dest / ".profile").read_text(encoding="ascii") != profile_id:
            raise InvalidCapture()
    revision = fingerprint(dest)
    stage_bytes = 0 if v2 else sum(p.stat().st_size for p in gallery.rglob("*") if p.is_file())
    if shutil.disk_usage(env.data).free < 256 * 1024**2 + stage_bytes:
        raise RuntimeError("STORAGE_LOW")
    with tempfile.TemporaryDirectory(dir=env.data, prefix="enroll-") as folder:
        tmp = Path(folder)
        video = tmp / "capture.avi"
        fast = None
        selected = []
        low_change = None
        if photo is None:
            if v2 and (assistant is not None or not env.backends[backend]["align_faces"]):
                fast = env.backends[backend]
            try:
                low_change = decode_clip(video, clip, fast=fast, progress=progress,
                                         cancelled=cancelled, selected=selected, portrait=portrait)
            except MultipleCats:
                return {"status": "ambiguous", "quality": {"v2": True},
                        "stills": [jpg for rank, jpg in selected if rank > 0]}
            if cancelled is not None and cancelled.is_set():
                return {"status": "cancelled"}
        stage = tmp / "gallery"

        # V2 checks the live gallery locally after extraction. V1 checks its staging copy.
        def exclude(path, names):
            return [name] if replace and Path(path) == dest.parent else []

        if any(p.is_symlink() for p in gallery.rglob("*")):
            raise InvalidCapture()
        if v2:
            stage.mkdir(mode=0o700)
        else:
            shutil.copytree(gallery, stage, ignore=exclude)
        config = {**env.backends, backend: dict(env.backends[backend], gallery_dir=str(stage))}
        if species == "dog":
            config[backend]["_enrolling"] = True
        manager = manager_type(tmp, config, lambda _: video)
        job = None
        assisted = False
        try:
            if assistant is not None:
                if phase:
                    phase("assist")
                job = _assisted(manager, stage, config[backend], group, name, light,
                                [jpg for _, jpg in selected], assistant, cancelled)
                if job and job["status"] != "completed":
                    if job["status"] != "cancelled":
                        job["stills"] = [jpg for rank, jpg in selected if rank > 0]
                    return job
                assisted = bool(job)
                if phase:
                    phase("checking" if assisted else "fallback")
                if assisted and progress:
                    progress(95)
                if not assisted and config[backend]["align_faces"]:
                    # Preserve the original full-mode input and timing if the helper is unavailable.
                    low_change = decode_clip(video, clip, cancelled=cancelled)
                    if cancelled is not None and cancelled.is_set():
                        return {"status": "cancelled"}
            if not job and v2:
                job = manager.start(
                    env.owner,
                    video.name if photo is None else "",
                    group,
                    name,
                    env.device,
                    species="cat_v2",
                    light=light,
                    photo_point=photo_point,
                    photo=base64.b64encode(photo).decode("ascii") if photo is not None else None,
                )
            elif not job:
                job = manager.start(env.owner, video.name, group, name, env.device, species=species)
            while job["status"] in {"queued", "running", "stopping"}:
                if cancelled is not None and cancelled.is_set() and job["status"] != "stopping":
                    manager.cancel(env.owner, job["id"])
                if progress:
                    value = job.get("progress", 0)
                    progress(20 + int(.8 * value) if fast else value)
                time.sleep(0.2)
                job = manager.status(env.owner, job["id"])
        finally:
            manager.close()
        if cancelled is not None and cancelled.is_set():
            return {"status": "cancelled"}
        items = job.get("results", [])
        report = quality_report(job, items)
        report["low_change"] = low_change
        if v2:
            report.update(v2=True, photo=photo is not None, aligned=config[backend]["align_faces"],
                          assisted=assisted, fallback=assistant is not None and not assisted)
            report.pop("qc")
        if any(row["status"] in ("pending_decision", "existing", "matched") for row in items):
            return {"status": "review", "quality": report}
        if job["status"] != "completed":
            message = str(job.get("message", ""))
            if v2:
                if any(t in message for t in ("多只猫", "多段", "选中位置")):
                    return {"status": "ambiguous", "quality": report,
                            "stills": [jpg for rank, jpg in selected if rank > 0]}
                if "清晰" in message:
                    report["rejection"] = "cat_quality"
                    return {"status": "insufficient", "quality": report}
            if any(t in message for t in ("黑边", "画面过暗", "有效分辨率不足")):
                report["rejection"] = "window"
                return {"status": "insufficient", "quality": report}
            if "轨迹过多" in message:
                return {"status": "ambiguous", "quality": report}
            return {"status": "failed", "quality": report}
        created = [r for r in items if r["status"] == "created"]
        if not created:
            return {"status": "insufficient", "quality": report}
        if len(created) != 1 or created[0]["pet_id"] != f"{group}/{name}":
            return {"status": "ambiguous", "quality": report}
        src = stage / group / name
        similar = _similar(gallery, group, name, src, config[backend]) if v2 else None
        if similar and (not review or not profile_id or replace):
            return {"status": "review", "quality": report}
        if profile_id is not None:
            (src / ".profile").write_text(profile_id, encoding="ascii")
        (src / "capture.json").write_text(json.dumps(report))
        report = archive_summary(src)
        if cancelled is not None and cancelled.is_set():
            return {"status": "cancelled"}
        if fingerprint(dest) != revision:
            return {"status": "duplicate"}
        proposal = Proposal(env.data, src, dest, revision, (species, f"{group}/{name}"), report)
        if review:
            proposal.similar = similar
            return {"status": "ready", "quality": report, "proposal": proposal,
                    "similar": similar, "preview": job.get("preview")}
        try:
            return proposal.confirm()
        finally:
            proposal.discard()


def quality_report(job, items):
    counts = job.get("qc_counts") or {}
    main = max(items, key=lambda r: (r["status"] == "created", r.get("valid_frames", 0)), default={})
    return {
        "valid": int(main.get("valid_frames", 0)),
        "samples": int(main.get("sample_count", 0)),
        "processed": int(job.get("processed_frames", 0)),
        "qc": {
            key: int(counts.get(key, 0)) for key in ("blurry", "too_small", "truncated", "outro_dark")
        },
    }


def archive_summary(path):
    """Older profiles do not retain the number of accepted or rejected frames."""
    import numpy as np

    report_path = path / "capture.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    if report.get("v2"):
        report.update(day=0, night=0)
    for kind in ("face", "bodies"):
        src = path / kind / "samples.npy"
        count = 0
        if src.is_file():
            if src.is_symlink() or src.stat().st_size > 8 * 1024**2:
                raise ValueError("档案样本异常")
            samples = np.load(src, allow_pickle=False)
            if samples.ndim != 2 or not np.isfinite(samples).all():
                raise ValueError("档案样本异常")
            count = len(samples)
            if report.get("v2"):
                meta = src.with_name("metadata.json")
                if meta.is_symlink() or samples.shape[1] != (384 if kind == "face" else 512):
                    raise ValueError("V2 档案样本异常")
                rows = json.loads(meta.read_text())
                if len(rows) != count or any(r["light"] not in ("day", "night") for r in rows):
                    raise ValueError("V2 档案光照信息异常")
                for row in rows:
                    report[row["light"]] += 1
            if kind == "face" and count > 1:
                unit = samples / np.maximum(np.linalg.norm(samples, axis=1, keepdims=True), 1e-8)
                similarity = unit @ unit.T
                # Illustrate near-duplicate samples without changing the lab's selection or scoring.
                report["similar_faces"] = bool(np.median(similarity[np.triu_indices(count, 1)]) >= 0.90)
        report[kind] = count
    return report


def fingerprint(directory):
    if directory.is_symlink():
        raise InvalidCapture()
    if not directory.exists():
        return None
    if not directory.is_dir():
        raise InvalidCapture()
    h = hashlib.sha256()
    for item in sorted(directory.rglob("*")):
        if item.is_symlink():
            raise InvalidCapture()
        if item.is_file():
            h.update(item.relative_to(directory).as_posix().encode() + b"\0")
            with item.open("rb") as fp:
                h.update(hashlib.file_digest(fp, "sha256").digest())
    return h.digest()


def _exchange(source, target):
    """Atomic on the board and Mac. Leave the old profile active on any failure."""
    lib = ctypes.CDLL(None, use_errno=True)
    paths = (os.fsencode(source), os.fsencode(target))
    if sys.platform == "darwin":
        result = lib.renamex_np(*paths, 2)  # RENAME_SWAP
    else:
        result = lib.renameat2(-100, paths[0], -100, paths[1], 2)  # AT_FDCWD, RENAME_EXCHANGE
    if result != 0:
        raise OSError(ctypes.get_errno(), "不能安全替换身份")


class Proposal:
    """A private gallery candidate. The source video is gone before review starts."""

    def __init__(self, root, src, dest, revision, key, report):
        self.temp = tempfile.TemporaryDirectory(dir=root, prefix="candidate-")
        self.path = Path(self.temp.name) / "new"
        self.dest = dest
        self.key = key
        self.revision = revision
        self.report = report
        self.similar = None
        src.rename(self.path)
        self.expected = fingerprint(self.path)

    def discard(self):
        if self.temp:
            self.temp.cleanup()
            self.temp = None

    def confirm(self, *, distinct=False):
        if (
            not self.temp
            or (self.similar and not distinct)
            or self.dest.parent.is_symlink()
            or fingerprint(self.dest) != self.revision
            or fingerprint(self.path) != self.expected
        ):
            raise InvalidCapture()
        self.dest.parent.mkdir(mode=0o700, exist_ok=True)
        if self.revision is None:
            self.path.rename(self.dest)
        else:
            _exchange(self.path, self.dest)
        self.discard()
        return {"status": "created", "key": self.key, "quality": self.report}
