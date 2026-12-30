# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-0ba7829b2924cd37
"""Describe the latest full frame in memory. Only the Mac's local MiniCPM may see it."""

import http.client
import logging
import secrets
import threading
import time
from urllib.parse import urlsplit

import cv2

from .description import caption
from .inference import LOCAL_MODEL, Model


def describe(model, frame):
    if model.mode != "local":
        raise ValueError("场景理解仅允许本机推理")
    if frame.shape[1] > 640:
        frame = cv2.resize(frame, (640, max(1, round(frame.shape[0] * 640 / frame.shape[1]))))
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("画面不可用")
    return describe_jpeg(model.config, jpg)


def local_connection(config, timeout):
    endpoint = urlsplit(config["endpoint"])
    if (
        endpoint.scheme != "http"
        or endpoint.hostname != "127.0.0.1"
        or config["model"] != LOCAL_MODEL
        or not endpoint.port
    ):
        raise ValueError("场景理解仅允许本机推理")
    return http.client.HTTPConnection("127.0.0.1", endpoint.port, timeout=timeout)


def describe_jpeg(config, jpg):
    return caption(local_connection(config, 11), config["token"], LOCAL_MODEL, jpg)


def observe_local(config, window):
    from . import observation

    payload = observation.template(config["prompt_config"], LOCAL_MODEL)
    return observation.observe(local_connection(config, 45), config, LOCAL_MODEL, payload, window)


class SceneReader(threading.Thread):
    def __init__(self, model, stream, sid):
        super().__init__(daemon=True, name="scene-reader")
        self.stream, self.sid = stream, sid
        self.aid = secrets.token_hex(16)
        self.stop = threading.Event()
        self.state = "initializing"
        self.result = None
        self.own = model.mode != "local" or not model.ready
        self.model = Model(model.runtime, "local") if self.own else model

    def run(self):
        try:
            if self.own:
                self.model.open(scene_only=True)
            if not self.model.ready:
                raise RuntimeError("本机模型不可用")
            self.state = "running"
            last = None
            failures = 0
            while not self.stop.wait(0.06):
                current = self.stream.preview_frame(self.sid)
                if not current:
                    break
                seq, ts, image = current
                if image is None or seq == last or time.perf_counter() - ts > 1.5:
                    continue
                last = seq
                try:
                    started = time.perf_counter()
                    caption = describe(self.model, image)
                    if self.stop.is_set():
                        break
                    duration = time.perf_counter() - started
                    self.result = (ts, caption, image.shape[1], image.shape[0])
                    failures = 0
                    self.state = "running"
                    print(
                        "Scene frame",
                        seq,
                        "inference ms",
                        round(duration * 1000),
                        "characters",
                        len(caption),
                        flush=True,
                    )
                    self.stop.wait(max(0, 2.5 - duration))
                except Exception as exc:
                    failures += 1
                    self.state = "error"
                    self.result = None
                    logging.warning("Local scene unavailable (%s)", type(exc).__name__)
                    if failures >= 3:
                        return
                    self.stop.wait(2)
        except Exception as exc:
            self.state = "error"
            logging.warning("Local scene initialization failed (%s)", type(exc).__name__)
        finally:
            if self.own:
                self.model.close()
            self.result = None

    def update(self, data):
        data.update(
            analysis_id=self.aid,
            analysis_status=self.state,
            subjects=[],
            scene_mode=True,
            scene_text="",
            recognition_ttl_ms=9000,
            overlay_ttl_ms=0,
            result_age_ms=None,
            recognition_age_ms=None,
            pet_gate_status=None,
        )
        result = self.result
        if result and self.state == "running" and data["status"] == "live":
            ts, text, w, h = result
            age = (time.perf_counter() - ts) * 1000
            if age < 9000:
                data.update(
                    result_age_ms=age,
                    recognition_age_ms=age,
                    result_frame_width=w,
                    result_frame_height=h,
                    scene_text=text,
                )
