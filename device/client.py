# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-4f7542874b6922a8
"""Transport shared by the terminal UI and the hardware adapter. Standard library only."""

import http.client
import json
import secrets
import ssl
import tempfile
import threading
import time
from contextlib import contextmanager
from urllib.parse import urlencode, urlsplit


class GatewayError(Exception):
    def __init__(self, status):
        super().__init__(f"Device gateway HTTP {status}")
        self.status = status


class DeviceClient:
    def __init__(self, host, port, ca_file, token_file):
        self.host, self.port = host, port
        self.context = ssl.create_default_context(cafile=ca_file)
        self.token_file = token_file
        self.session = self.pending = None
        self._state = None
        self.paired = False

    @classmethod
    def mac(cls, folder):
        cfg = folder / "mac.json"
        cert = folder / "mac.pem"
        if any(f.is_symlink() or not f.is_file() or f.stat().st_mode & 0o077 for f in (cfg, cert)):
            raise ValueError("Mac 尚未配对")
        url = urlsplit(json.loads(cfg.read_text())["url"])
        if not (
            url.scheme == "https"
            and url.hostname
            and url.hostname.endswith(".local")
            and url.port == 18883
            and not (url.path or url.username or url.password or url.fragment or url.query)
        ):
            raise ValueError("Mac 配对地址无效")
        client = cls(url.hostname, url.port, str(cert), cfg)
        client.paired = True
        client.authorization()
        return client

    def authorization(self):
        if self.paired:
            token = json.loads(self.token_file.read_text())["device_token"]
        else:
            with open(self.token_file, encoding="ascii") as stream:
                token = stream.read(128).strip()
        if not isinstance(token, str) or not 32 <= len(token) <= 128:
            raise ValueError("设备未配对")
        return "Bearer " + token

    @contextmanager
    def _open(self, route, query=None, body=None, timeout=10):
        path = "/api/device/" + route
        if query:
            path += "?" + urlencode({k: v for k, v in query.items() if v is not None})
        headers = {"Authorization": self.authorization()}
        conn = http.client.HTTPSConnection(self.host, self.port, context=self.context, timeout=timeout)
        try:
            if body is None:
                conn.request("GET", path, headers=headers)
            elif isinstance(body, (bytes, bytearray)):
                headers["Content-Type"] = "application/octet-stream"
                conn.request("POST", path, body, headers)
            else:
                headers["Content-Type"] = "application/json"
                conn.request("POST", path, json.dumps(body).encode(), headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise GatewayError(response.status)
                yield response
        finally:
            conn.close()

    def _json(self, route, **kwargs):
        with self._open(route, **kwargs) as response:
            data = response.read(262145)
            if len(data) > 262144:
                raise ValueError("Response too large")
            return json.loads(data)

    def health(self):
        data = self._json("health", timeout=4)
        if self.paired and (data["source"] != "camera" or data.get("engine") != "mac-local"):
            raise ValueError("Mac 模式不匹配")
        return data

    def observe(self, packet):
        if not self.paired or self.session:
            raise ValueError("需要已配对且空闲的 Mac")
        data = self._json("pet-observation", body=packet, timeout=52)
        if data.get("model") != "minicpm-v-4.7-1b-q8_0":
            raise ValueError("Mac 本地模型不匹配")
        return data

    def enroll(self, body, replace_id=None):
        if not self.paired or self.session:
            raise ValueError("仅允许通过已配对的 Mac 录入身份")
        return self._json("enroll", query={"replace_id": replace_id}, body=body, timeout=120)

    def features(self, body, *, cancelled=None):
        from v2_features import REPLY_LIMIT, ROUTE

        if not self.paired or self.session:
            raise ValueError("需要已配对且空闲的 Mac")
        health = self.health()
        if health["session_id"] or health.get("v2_features") is not True:
            raise ValueError("Mac 未启用辅助建档或正在观察")
        if cancelled is not None and cancelled.is_set():
            return None
        with self._open(ROUTE, body=body, timeout=36) as response:
            data = response.read(REPLY_LIMIT + 1)
            if len(data) > REPLY_LIMIT:
                raise ValueError("辅助建档数据过大")
            return json.loads(data)

    def enrollment(self, ticket, decision):
        if not self.paired or self.session:
            raise ValueError("请先停止观察")
        return self._json("enrollment", body={"ticket": ticket, "decision": decision}, timeout=15)

    def start(self, scene_mode=False):
        # Recover an existing lease after loss of the POST response or a reboot.
        health = self.health()
        active = health["session_id"]
        if self.paired and active and health["scene_mode"] != scene_mode:
            raise GatewayError(409)
        if not active:
            self.pending = self.pending or secrets.token_hex(16)
            active = self._json("start", body={"request_id": self.pending, "scene_mode": scene_mode})[
                "session_id"
            ]
        self.pending = self._state = None
        self.session = active
        return self.poll()

    def scene(self, enabled):
        if not self.session:
            raise GatewayError(404)
        self._state = None
        self._json("scene", body={"session_id": self.session, "enabled": enabled}, timeout=25)
        return self.poll()

    def poll(self):
        """Call only while the device is active. A status request renews the lease."""
        if not self.session:
            self._state = None
            return None
        sent = time.monotonic()
        try:
            data = self._json("status", query={"session_id": self.session})
        except GatewayError as exc:
            self._state = None
            if exc.status != 404:
                raise
            self.session = None
            return None
        except (ValueError, OSError, http.client.HTTPException):
            self._state = None
            raise
        if data["session_id"] != self.session:
            self._state = None
            return None
        self._state = sent, data
        return self.current()

    def current(self):
        snapshot = self._state
        if not snapshot:
            return None
        sent, data = snapshot
        if data["session_id"] != self.session:
            return None
        age = (time.monotonic() - sent) * 1000
        out = dict(data, subjects=[])
        out["scene_text"] = ""
        for key in ("recognition_age_ms", "result_age_ms"):
            if data[key] is not None:
                out[key] = data[key] + age
        if data["stale"] or data["status"] != "live" or out["result_age_ms"] is None:
            return out
        if out["result_age_ms"] >= data["recognition_ttl_ms"]:
            out["stale"] = True
            return out
        if data.get("scene_mode"):
            out["scene_text"] = data.get("scene_text", "")
            return out
        for subject in data["subjects"]:
            item = dict(subject)
            if (
                out["recognition_age_ms"] is None
                or out["recognition_age_ms"] >= data["recognition_ttl_ms"]
            ):
                item = {k: item[k] for k in ("species", "track_id", "bbox_xyxy") if k in item}
                item.update(
                    confirmed=False, pet_id=None, name=None, behavior="unknown", emotion="unknown"
                )
            if out["result_age_ms"] >= data["overlay_ttl_ms"]:
                item.pop("bbox_xyxy", None)
            out["subjects"].append(item)
        return out

    def stop(self):
        self._state = None
        if self.session:
            try:
                self._json("stop", body={"session_id": self.session}, timeout=45)
            except GatewayError as exc:
                if exc.status != 404:
                    raise
            self.session = None

    def pets(self, day=None):
        return self._json("pets", query={"date": day})

    def events(self, pet_id, day=None, page=1):
        return self._json("events", query={"pet_id": pet_id, "date": day, "page": page, "limit": 3})

    def event(self, event_id):
        return self._json("event", query={"id": event_id})

    @contextmanager
    def recording(self, event_id, directory, max_bytes=32 * 1024 * 1024):
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".mp4") as clip:
            with self._open("media", {"id": event_id}, timeout=125) as response:
                length = int(response.getheader("Content-Length", "0"))
                if not 0 < length <= max_bytes or response.getheader("Content-Type") != "video/mp4":
                    raise ValueError("Invalid recording or cache limit exceeded")
                while clip.tell() < length:
                    chunk = response.read(min(65536, length - clip.tell()))
                    if not chunk:
                        raise OSError("Incomplete recording")
                    clip.write(chunk)
            clip.flush()
            yield clip.name


class MacFeed(threading.Thread):
    """Only forward a new frame when the last write has finished and the user owns the session."""

    def __init__(self, link):
        super().__init__(name="mac-frames", daemon=True)
        self.link = link
        self.ready = threading.Event()
        self.pending = None
        self.next_frame = 0
        self.sent = self.sent_bytes = 0
        self.start()

    def submit(self, frame):
        now = time.monotonic()
        link = self.link
        if (
            not link.lease
            or not link.client.session
            or self.pending is not None
            or now < self.next_frame
        ):
            return
        self.next_frame = now + 1 / 13
        jpg = bytes(frame.to_jpeg(quality=82).to_bytes())
        if 4 <= len(jpg) <= 512 * 1024:
            self.pending = (link.client.session, jpg)
            self.ready.set()

    def run(self):
        link = self.link
        client = link.client
        conn = http.client.HTTPSConnection(client.host, client.port, timeout=4, context=client.context)
        try:
            while not link.done.is_set():
                if not self.ready.wait(0.2):
                    if not link.lease:
                        conn.close()
                    continue
                self.ready.clear()
                sid, jpg = self.pending
                try:
                    if not link.lease or sid != client.session or link.done.is_set():
                        continue
                    if conn.sock is None:
                        conn.connect()
                    if not link.lease or sid != client.session or link.done.is_set():
                        continue
                    conn.request(
                        "POST",
                        "/api/device/frame",
                        jpg,
                        {
                            "Authorization": client.authorization(),
                            "Content-Type": "image/jpeg",
                            "X-Session-Id": sid,
                        },
                    )
                    with conn.getresponse() as r:
                        if r.status != 204:
                            raise GatewayError(r.status)
                        r.read()
                    self.sent += 1
                    self.sent_bytes += len(jpg)
                except (http.client.HTTPException, OSError, GatewayError, ValueError):
                    conn.close()
                    if link.lease and sid == client.session:
                        link.lease = False
                        link.error = "Mac 传输中断，已停止"
                        link.drop.set()
                finally:
                    self.pending = None
                    del jpg
        finally:
            conn.close()
