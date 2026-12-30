# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-ae03594e7fd059ff
"""Scope checked projections of active, reviewed and finalized behavior events."""

import hmac
import secrets
import shutil
import subprocess
import threading
from collections import Counter
from datetime import UTC, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

from .runtime import GROUP, SPECIES, private_dir

SHANGHAI = ZoneInfo("Asia/Shanghai")
UNASSIGNED = "unassigned"
ACTIVE = {"active", "confirming", "uncertain"}


def today():
    return datetime.now(SHANGHAI).date()


def bounds(day):
    start = datetime.combine(day, time.min, SHANGHAI)
    return tuple(
        x.astimezone(UTC).isoformat(timespec="milliseconds") for x in (start, start + timedelta(days=1))
    )


def visible_actions(actions, species):
    from petbot_vision.runners.gemini_live import (
        BEHAVIOR_LABELS,
        EMOTION_DETAIL_PARENTS,
        EMOTION_LABELS,
    )

    behavior = actions.get("behavior") or {}
    emotion = actions.get("emotion") or {}
    detail = emotion.get("detail")
    b = behavior.get("label", "unknown")
    e = emotion.get("label", "unknown")
    if not behavior.get("evidence") or b not in BEHAVIOR_LABELS:
        b = "unknown"
    if not emotion.get("evidence") or e not in EMOTION_LABELS:
        e = "unknown"
    return dict(
        behavior=b,
        emotion=e,
        emotion_detail=detail
        if species == "cat" and EMOTION_DETAIL_PARENTS.get(detail) == e
        else "unknown",
        behavior_evidence=str(behavior.get("evidence") or "")[:100],
        emotion_evidence=str(emotion.get("evidence") or "")[:100],
    )


@lru_cache(maxsize=512)
def _probe(path, mtime, size):
    try:
        return (
            subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name",
                    "-of",
                    "csv=p=0",
                    path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=True,
            ).stdout.strip()
            == b"h264"
        )
    except (OSError, subprocess.SubprocessError):
        return False


class Records:
    def __init__(self, session):
        self.session = session
        self.env = session.runtime
        self.store = session.store
        self.scope = session.scope
        self.cache = private_dir(self.env.data / "playback")
        self.encoding = threading.Lock()
        self.refresh()

    def refresh(self):
        keyfile = self.env.root / "alias.key"
        if not keyfile.exists():
            keyfile.write_bytes(secrets.token_bytes(32))
        key = keyfile.read_bytes()
        by_alias = {}
        by_id = {}
        for sp, rows in self.env.catalog().items():
            for p in rows:
                value = "\0".join((self.scope, sp, GROUP, p["id"]))
                alias = hmac.digest(key, value.encode(), "sha256").hex()[:24]
                by_alias[alias] = (sp, p["id"])
                by_id[sp, p["id"]] = dict(
                    pet_id=alias, species=sp, name=p["name"], portrait=p["has_thumbnail"]
                )
        self.by_alias, self.by_id = by_alias, by_id

    def portrait(self, alias):
        from petbot_vision.identity_archive import resolve_thumbnail_path

        sp, raw_id = self.by_alias[alias]
        path = resolve_thumbnail_path(self.env.backends[SPECIES[sp]], raw_id)
        if not path:
            raise FileNotFoundError()
        return path

    def identity(self, sp, identity):
        if identity and identity.get("matched") is True and identity.get("group") == GROUP:
            return self.by_id.get((sp, identity.get("pet_id")))

    def status(self, sid):
        state = self.session.status(sid)
        age = state.get("result_age_ms")
        recognition = state.get("recognition_age_ms", age)
        ttl = state["recognition_ttl_ms"]
        pets = []
        fresh = (
            state["status"] == "live"
            and state["analysis_status"] == "running"
            and age is not None
            and age < ttl
            and state.get("pet_gate_status") not in {"waiting", "holding"}
        )
        recognized = (
            fresh
            and recognition is not None
            and recognition < ttl
            and state.get("model_connection") not in ("error", "reconnecting", "waiting_for_pet")
        )
        if fresh:
            # A simultaneous conflict cannot be resolved by the detector's ordering.
            matches = [
                self.identity(s["category"], s.get("actions", {}).get("identity"))
                if recognized
                else None
                for s in state["subjects"]
            ]
            claims = Counter(p["pet_id"] for p in matches if p)
            for s, pet in zip(state["subjects"][:4], matches[:4], strict=True):
                sp = s["category"]
                if sp not in SPECIES:
                    continue
                actions = s.get("actions", {}) if recognized else {}
                if pet and claims[pet["pet_id"]] > 1:
                    pet = None
                event = (actions.get("behavior") or {}).get("event") or {}
                item = dict(
                    species=sp,
                    track_id=s.get("track_id"),
                    pet_id=None,
                    name=None,
                    confirmed=bool(pet),
                    state=event.get("status"),
                    **visible_actions(actions, sp),
                )
                if pet:
                    item.update(pet)
                if age < state["overlay_ttl_ms"] and s.get("bbox_xyxy"):
                    item["bbox_xyxy"] = [round(v, 1) for v in s["bbox_xyxy"]]
                pets.append(item)
        fields = (
            "session_id",
            "analysis_id",
            "status",
            "analysis_status",
            "overlay_ttl_ms",
            "recognition_ttl_ms",
            "result_frame_width",
            "result_frame_height",
            "result_age_ms",
        )
        return dict(
            {k: state.get(k) for k in fields},
            subjects=pets,
            scene_mode=state.get("scene_mode", False),
            scene_text=state.get("scene_text", "") if fresh else "",
            recognition_age_ms=recognition,
            source="replay" if self.session.is_file else "camera",
            model_ready=state["analysis_status"] == "running"
            if state.get("scene_mode")
            else bool(self.session.model.ready and state.get("model_connection") != "reconnecting"),
            recording_error=bool(state.get("recording_failed_count")),
            stale=age is not None and not fresh,
        )

    def _eligible(self, record):
        return (
            record.get("record_kind") == "behavior_event"
            and record.get("input_kind", "replay") == ("replay" if self.session.is_file else "camera")
            and record.get("channel_id") == "1"
            and record.get("identity_group") == GROUP
            and record.get("identity_enabled") is True
            and not record.get("free_output_enabled")
        )

    def _file(self, rid):
        path = self.store.media(self.scope, rid)
        if path.is_symlink() or path.resolve().parent != self.env.logs:
            raise FileNotFoundError()
        stat = path.stat()
        if not stat.st_size or not _probe(path, stat.st_mtime_ns, stat.st_size):
            raise OSError("INVALID_CLIP")
        return path

    def event(self, rid):
        r = self.store.get(self.scope, rid)
        if not self._eligible(r):
            raise FileNotFoundError()
        subjects = r.get("result", {}).get("subjects") or []
        if len(subjects) != 1:
            raise FileNotFoundError()
        s = subjects[0]
        sp = s["category"]
        identity = s["actions"].get("identity")
        pet = self.identity(sp, identity)
        ids = r.get("identity_results") or []
        if pet and (len(ids) != 1 or ids[0].get("category") != sp or self.identity(sp, ids[0]) != pet):
            pet = None
        clip = r["clip_status"]
        if clip == "ready":
            try:
                self._file(rid)
            except OSError:
                clip = "failed"
        return dict(
            id=rid,
            species=sp,
            pet_id=pet["pet_id"] if pet else UNASSIGNED,
            name=pet["name"] if pet else None,
            status=r["event_status"],
            start_at=r["event_start_at"],
            end_at=r.get("event_end_at"),
            updated_at=r["updated_at"],
            duration_seconds=r["event_duration_seconds"],
            observation_count=r["observation_count"],
            uncertain_ranges=r.get("uncertain_ranges", []),
            clip_status=clip,
            clip_complete=r.get("clip_complete", False),
            playable=clip == "ready",
            **visible_actions(s["actions"], sp),
        )

    def daily(self, day):
        start, end = bounds(day)
        rows = {}
        snapshot = None
        page = 1
        while True:
            batch = self.store.list(
                self.scope,
                channel_id="1",
                identity_enabled=True,
                created_from=start,
                created_before=end,
                page=page,
                snapshot=snapshot,
                limit=100,
            )
            for item in batch["items"]:
                if not self._eligible(item):
                    continue
                try:
                    event = self.event(item["id"])
                except FileNotFoundError:
                    continue
                if start <= event["start_at"] < end:
                    rows[event["id"]] = event
            if page >= batch["pages"]:
                break
            snapshot, page = batch["snapshot"], page + 1
        return sorted(rows.values(), key=lambda e: (e["start_at"], e["id"]), reverse=True)

    def pets(self, day):
        pets = {
            p["pet_id"]: dict(
                p,
                recent=None,
                total=0,
                pending=0,
                eating={"count": 0, "seconds": 0},
                drinking={"count": 0, "seconds": 0},
            )
            for p in self.by_id.values()
        }
        unknown = 0
        for event in self.daily(day):
            pet = pets.get(event["pet_id"])
            if not pet:
                unknown += 1
                continue
            pet["total"] += 1
            if not pet["recent"]:
                pet["recent"] = {k: event[k] for k in ("behavior", "emotion", "start_at", "status")}
            if event["status"] in ACTIVE:
                pet["pending"] += 1
            if event["status"] == "completed" and event["behavior"] in ("eating", "drinking"):
                item = pet[event["behavior"]]
                item["count"] += 1
                item["seconds"] = round(item["seconds"] + event["duration_seconds"], 3)
        return dict(date=day.isoformat(), pets=list(pets.values()), unassigned_count=unknown)

    def events(self, alias, day, page, limit):
        if alias != UNASSIGNED and alias not in self.by_alias:
            raise FileNotFoundError()
        rows = [e for e in self.daily(day) if e["pet_id"] == alias]
        pages = max(1, (len(rows) + limit - 1) // limit)
        page = min(page, pages)
        return dict(
            date=day.isoformat(),
            page=page,
            pages=pages,
            total=len(rows),
            items=rows[(page - 1) * limit : page * limit],
        )

    def media(self, rid):
        item = self.event(rid)
        if not item["playable"]:
            raise RuntimeError(
                "PROCESSING" if item["clip_status"] in ("recording", "pending") else "CLIP_FAILED"
            )
        raw = self._file(rid)
        # Copy for small decoders. Restore strictly increasing presentation times at
        # segment joins, retain each source frame and leave the master untouched.
        stat = raw.stat()
        out = self.cache / f"{rid}-{stat.st_mtime_ns}-{stat.st_size}.mp4"
        with self.encoding:
            if (
                out.is_file()
                and not out.is_symlink()
                and _probe(out, out.stat().st_mtime_ns, out.stat().st_size)
            ):
                return out
            if shutil.disk_usage(self.cache).free < max(256 * 1024**2, stat.st_size * 2):
                raise RuntimeError("STORAGE_LOW")
            temp = out.with_suffix(".tmp.mp4")
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-v",
                        "error",
                        "-xerror",
                        "-i",
                        raw,
                        "-an",
                        "-vf",
                        "scale=640:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                        "pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1,settb=1/1000,"
                        "setpts='if(eq(N,0),0,max(PTS,PREV_OUTPTS+1))'",
                        "-fps_mode",
                        "passthrough",
                        "-enc_time_base",
                        "1:1000",
                        "-c:v",
                        "libx264",
                        "-bf",
                        "0",
                        "-threads",
                        "2",
                        "-preset",
                        "veryfast",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        temp,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=120,
                )
                if not _probe(temp, temp.stat().st_mtime_ns, temp.stat().st_size):
                    raise RuntimeError("CLIP_FAILED")
                temp.replace(out)
            except (OSError, subprocess.SubprocessError):
                raise RuntimeError("CLIP_FAILED") from None
            finally:
                temp.unlink(missing_ok=True)
        return out
