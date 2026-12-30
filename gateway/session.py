# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-c920ec2b0ae1da41
"""A single authenticated stream lease with independent capture and analysis."""

import asyncio
import json
import logging
import secrets
import threading
import time
from dataclasses import asdict

from .inference import Model
from .runtime import GROUP
from .scene import SceneReader
from .source import Replay, camera_url


class IdentityPreview(threading.Thread):
    """No VLM service. Keep local tracking and identity, never invent actions."""

    def __init__(self, runtime, stream, sid):
        super().__init__(daemon=True, name="identity-preview")
        self.runtime, self.stream, self.sid = runtime, stream, sid
        self.aid = secrets.token_hex(16)
        self.stop = threading.Event()
        self.result = None
        self.state = "initializing"

    def run(self):
        from petbot_vision.runners.factory import create_runner
        from petbot_vision.runners.pet_identity_fusion import PetIdentityAssociator
        from petbot_vision.runners.yolo_track_fusion import (
            YoloPetTrackFusion,
            recommended_tracking_fps,
        )

        cfg = self.runtime.backends
        detector = identity = None
        try:
            detector = create_runner(cfg["animal_detect"], self.runtime.device)
            identity = PetIdentityAssociator(
                dict(cfg["animal_identity"], gallery_group=GROUP),
                self.runtime.device,
                dog_config=dict(cfg["dog_identity"], gallery_group=GROUP),
            )
            track = YoloPetTrackFusion()
            interval = 1 / recommended_tracking_fps(self.runtime.device)
            previous = last_id = 0
            self.state = "running"
            while not self.stop.wait(0.012):
                frame = self.stream.preview_frame(self.sid)
                if not frame:
                    break
                _, ts, image = frame
                if image is None or ts - previous < interval or time.perf_counter() - ts >= 3:
                    continue
                previous = ts
                pets = detector.predict(image)
                h, w = image.shape[:2]
                current = track.observe_yolo(ts, w, h, pets)
                if ts - last_id >= 1:
                    last_id = ts
                    identity.observe_frame(image, ts, species={p.category for p in pets})
                    observed = identity.enrich_prediction(current)
                    track.apply_vlm_prediction(observed)
                    current = track.build_latest_fused_prediction(observed)
                self.result = (ts, last_id, w, h, [asdict(s) for s in current.subjects])
            self.state = "stopped"
        except Exception:
            self.state = "error"
            logging.error("Local identity unavailable")
        finally:
            if identity:
                identity.close()
            if detector:
                detector.close()

    def update(self, data):
        data.update(
            analysis_id=self.aid,
            analysis_status=self.state,
            subjects=[],
            recognition_ttl_ms=3000,
            overlay_ttl_ms=1000,
            result_age_ms=None,
        )
        if self.result and self.state == "running":
            ts, sample, width, height, subjects = self.result
            data.update(
                subjects=subjects,
                result_age_ms=(time.perf_counter() - ts) * 1000,
                result_frame_width=width,
                result_frame_height=height,
                recognition_age_ms=(time.perf_counter() - sample) * 1000,
            )


class Session:
    def __init__(self, runtime, source, mode):
        from petbot_vision.live_channels import LiveChannels
        from petbot_vision.live_logs import LiveLogStore

        self.runtime = runtime
        self.source = source
        self.model = Model(runtime, mode)
        self.is_file = source != "camera"
        self.path = (
            runtime.source(source, remote=mode == "private")
            if self.is_file
            else camera_url(runtime.settings)
        )
        if (
            not self.is_file
            and mode == "private"
            and runtime.settings["camera"].get("private_inference") is not True
        ):
            raise ValueError("设备未获私有节点推理授权")

        class ObservationStore(LiveLogStore):
            def recorder(store, scope, context):
                tags = dict(
                    input_kind="replay" if self.is_file else "camera",
                    model_variant=self.model.config["model"],
                    revision_lab=runtime.revision,
                )
                if self.is_file:
                    tags["input_sha256"] = runtime.sources[source]["sha256"]
                return super().recorder(scope, dict(context, **tags))

        self.store = ObservationStore(runtime.logs)
        self.channels = LiveChannels(runtime.backends, log_store=self.store)
        self.scope = self.channels.scope("device", runtime.owner)
        self.lock = threading.RLock()
        self.sid = self.entry = self.replay = self.local = None
        self.requests = {}
        self.input_failed = False
        self.last_stop = None
        self.thread = None
        self.stopping = threading.Event()

    def open(self):
        if self.is_file:
            # Initialize the detector and its font / compute caches off the media clock.
            import numpy as np
            from petbot_vision.runners.factory import create_runner

            runner = create_runner(self.runtime.backends["animal_detect"], self.runtime.device)
            try:
                runner.predict_at(np.full((480, 640, 3), 110, dtype=np.uint8), 0.0)
            finally:
                runner.close()
        self.model.open()
        print("Model:", self.mode_status(), flush=True)

    def mode_status(self):
        return self.model.config["model"] if self.model.ready else self.model.reason

    def start(self, request, *, scene=False):
        with self.lock:
            if request in self.requests:
                return self.requests[request]
            if self.sid:
                raise RuntimeError("BUSY")
            options = None if scene else self.model.analysis()
            self.replay = Replay(self.path) if self.is_file else None
            url = self.replay.url if self.replay else self.path
            try:
                data = self.channels.start(
                    self.scope, "1", dict(stream_url=url), options, keep_alive=False
                )
            except Exception:
                if self.replay:
                    self.replay.close()
                raise
            self.sid = data["session_id"]
            self.entry = self.channels.require(self.scope, "1", self.sid)
            self.stopping.clear()
            self.input_failed = False
            self.local = None
            self.semantic_time = self.inference_ms = None
            self.started = time.monotonic()
            if not options:
                self._fallback(scene)
                data["analysis_id"] = self.local.aid
            info = dict(session_id=self.sid, analysis_id=data["analysis_id"], status=data["status"])
            self.requests[request] = info
            if len(self.requests) > 256:
                del self.requests[next(iter(self.requests))]
            self.thread = threading.Thread(target=self._watch, args=(self.sid,), daemon=True)
            self.thread.start()
            return info

    def _fallback(self, scene=False):
        self.local = (
            SceneReader(self.model, self.entry.stream, self.sid)
            if scene
            else IdentityPreview(self.runtime, self.entry.stream, self.sid)
        )
        self.local.start()

    @property
    def scene_mode(self):
        return isinstance(self.local, SceneReader)

    def select_scene(self, sid, enabled):
        """Change only the consumer. Camera, playback position and lease remain live."""
        with self.lock:
            if self.sid != sid or self.stopping.is_set():
                raise LookupError("SESSION_ENDED")
            if self.scene_mode == enabled and (not self.local or self.local.is_alive()):
                return
            stream = self.entry.stream
            if self.local:
                self.local.stop.set()
                self.local.join(timeout=14)
                if self.local.is_alive():
                    raise RuntimeError("STOPPING")
            else:
                stream.stop_analysis()
            self.semantic_time = self.inference_ms = None
            if enabled:
                self._fallback(True)
                return
            self.local = None
            options = self.model.analysis()
            if options:
                deadline = time.monotonic() + 6
                while stream.analysis_busy() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not stream.analysis_busy():
                    try:
                        self.channels.analyze(self.scope, "1", sid, options)
                        return
                    except (RuntimeError, ValueError):
                        logging.warning("Pet analysis unavailable after scene switch")
                self.model.ready = False
                self.model.reason = "ANALYSIS_ERROR"
            self._fallback()

    def _watch(self, sid):
        last_result = None
        first = False
        first_at = previous_at = next_report = None
        longest_gap = 0.0
        seen = 0
        timeline = self.runtime.root / (sid + ".jsonl")
        # Stream.status() does not renew the device lease.
        while not self.stopping.wait(0.1):
            with self.lock:
                if self.sid != sid or self.stopping.is_set():
                    return
                s = self.entry.stream.status()
                if (
                    self.replay
                    and (self.local.state if self.local else s["analysis_status"]) == "running"
                ):
                    self.replay.ready.set()
                if s["frames_read"] and not first:
                    first = True
                    first_at = previous_at = time.monotonic()
                    next_report = first_at + 30
                    print(
                        "First frame (ms)", round((time.monotonic() - self.started) * 1000), flush=True
                    )
                if first and not self.is_file:
                    now = time.monotonic()
                    longest_gap = max(longest_gap, now - previous_at)
                    if s["frames_read"] != seen:
                        seen, previous_at = s["frames_read"], now
                    if now >= next_report:
                        print(
                            "Camera",
                            round(now - first_at, 2),
                            "s",
                            seen,
                            "frames",
                            s["frame_width"],
                            s["frame_height"],
                            round((seen - 1) / (now - first_at), 2),
                            "avg fps",
                            round(longest_gap, 2),
                            "max observed gap (s)",
                            s["status"],
                            self.local.state if self.local else s["analysis_status"],
                            flush=True,
                        )
                        next_report += 30
                # A transport failure must interrupt the runner while the event is
                # still active. Only a clean EOF may use the left-view grace period.
                if self.replay and (self.replay.failed or s["status"] == "error"):
                    self.input_failed = True
                    logging.warning("Video input interrupted after %s frames", s["frames_read"])
                    break
                if s["status"] in ("stopped", "error"):
                    break
                if self.replay and self.replay.ended and time.monotonic() - self.replay.ended >= 12:
                    break
                if s["analysis_status"] == "error" and not self.local:
                    self.model.ready = False
                    self.model.reason = "ANALYSIS_ERROR"
                    self._fallback()
                if self.local:
                    last_result = None
                    continue
                # Tracking frames carry forward the last VLM latency. Do not let
                # the high-frequency detector renew the age of that judgment.
                if (
                    s["inference_ms"] is not None
                    and s["inference_ms"] != self.inference_ms
                    and any("behavior" in p["actions"] for p in s["subjects"])
                ):
                    self.inference_ms = s["inference_ms"]
                    self.semantic_time = (
                        time.monotonic() - self.inference_ms / 1000 - (s["result_age_ms"] or 0) / 1000
                    )
                    last_result = self.semantic_time
                if last_result:
                    data = {
                        "elapsed": round(last_result - self.started, 3),
                        "inference_ms": round(self.inference_ms),
                        "subjects": [
                            {
                                "species": p["category"],
                                "track": p["track_id"],
                                "pet_id": (p["actions"].get("identity") or {}).get("pet_id"),
                                "behavior": (p["actions"].get("behavior") or {}).get("label"),
                                "emotion": (p["actions"].get("emotion") or {}).get("label"),
                                "behavior_evidence": (p["actions"].get("behavior") or {}).get(
                                    "evidence"
                                ),
                                "emotion_evidence": (p["actions"].get("emotion") or {}).get("evidence"),
                                "event_state": (
                                    (p["actions"].get("behavior") or {}).get("event") or {}
                                ).get("status"),
                            }
                            for p in s["subjects"]
                        ],
                    }
                    try:
                        with timeline.open("a") as log:
                            log.write(json.dumps(data, ensure_ascii=False) + "\n")
                    except OSError:
                        logging.warning("Observation storage unavailable")
                    print(
                        "Observation",
                        round(last_result - self.started, 2),
                        [
                            (
                                p["category"],
                                p["actions"].get("behavior", {}).get("label"),
                                bool(p["actions"].get("identity", {}).get("matched")),
                            )
                            for p in s["subjects"]
                        ],
                        "ms",
                        round(self.inference_ms),
                        flush=True,
                    )
                    last_result = None
        with self.lock:
            if sid == self.sid and not self.stopping.is_set():
                self.stop(sid)

    def status(self, sid):
        with self.lock:
            if not self.sid or self.sid != sid or self.stopping.is_set():
                raise LookupError("SESSION_ENDED")
            s = self.channels.status(self.scope, "1")
            if self.local:
                self.local.update(s)
            elif self.semantic_time is not None:
                s["recognition_age_ms"] = (time.monotonic() - self.semantic_time) * 1000
            if self.replay and self.replay.ended:
                s.update(status="error" if self.replay.failed else "finishing", subjects=[])
            return s

    def stop(self, sid):
        with self.lock:
            if sid == self.last_stop and not self.sid:
                return
            if not self.sid or sid != self.sid:
                raise LookupError("SESSION_ENDED")
            self.stopping.set()
            entry = self.entry
            if self.local:
                self.local.stop.set()
            entry.stream.stop()
            if self.replay:
                self.replay.close()
            if self.local:
                self.local.join(timeout=15)
            deadline = time.monotonic() + 20
            while (
                entry.stream.capture_busy()
                or entry.stream.analysis_busy()
                or (self.local and self.local.is_alive())
            ):
                if time.monotonic() > deadline:
                    raise RuntimeError("STOPPING")
                time.sleep(0.05)
            state = entry.stream.status()
            print(
                "Captured",
                state["frames_read"],
                "frames at",
                round(state["display_fps"], 1),
                "fps",
                state["frame_width"],
                state["frame_height"],
                flush=True,
            )
            self.last_stop, self.sid = self.sid, None
            self.local = self.entry = self.replay = None

    async def close(self):
        try:
            if self.sid:
                await asyncio.to_thread(self.stop, self.sid)
        finally:
            try:
                await self.channels.close()
                await asyncio.to_thread(self.store.close)
            finally:
                self.model.close()
