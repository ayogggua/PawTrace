# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-cbc332ec4a6ccc56
"""Touch navigation, nonblocking control, and pet-themed UI for the 640x480 terminal."""

import datetime as dt
import math
import queue
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, suppress

LABELS = {
    "eating": "进食",
    "drinking": "饮水",
    "sniffing": "嗅闻",
    "playing": "玩耍",
    "lying": "趴卧",
    "standing": "站立",
    "sitting": "坐着",
    "walking": "行走",
    "running": "奔跑",
    "grooming": "理毛",
    "sleeping": "睡觉",
    "jumping": "跳跃",
    "hiding": "躲藏",
    "scratching": "抓挠",
    "relaxed": "放松",
    "attentive": "关注",
    "excited": "兴奋",
    "uneasy": "不安",
    "curious": "好奇",
    "alert": "警觉",
    "tense": "紧张",
    "fearful": "害怕",
    "irritated": "烦躁",
    "active": "进行中",
    "completed": "已结束",
    "interrupted": "已中断",
    "confirming": "待确认",
    "uncertain": "待确认",
}
SHANGHAI = dt.timezone(dt.timedelta(hours=8))

# Direction C warm charcoal + apricot amber + mint/sky palette (RGB tuples)
PALETTE = {
    "bg": (23, 21, 28),
    "card": (35, 32, 43),
    "card_hi": (43, 39, 54),
    "line": (56, 51, 69),
    "amber": (255, 186, 105),
    "amber_ink": (36, 22, 10),
    "mint": (124, 227, 181),
    "water": (142, 197, 255),
    "coral": (255, 134, 126),
    "white": (248, 245, 250),
    "muted": (165, 158, 179),
    "glass": (23, 21, 28),
}

MOOD_MAP = {
    "relaxed": ("relaxed", "mint"),
    "放松": ("relaxed", "mint"),
    "attentive": ("attentive", "amber"),
    "curious": ("attentive", "amber"),
    "alert": ("attentive", "amber"),
    "关注": ("attentive", "amber"),
    "好奇": ("attentive", "amber"),
    "警觉": ("attentive", "amber"),
    "excited": ("excited", "water"),
    "兴奋": ("excited", "water"),
    "uneasy": ("uneasy", "coral"),
    "tense": ("uneasy", "coral"),
    "fearful": ("uneasy", "coral"),
    "irritated": ("uneasy", "coral"),
    "不安": ("uneasy", "coral"),
    "紧张": ("uneasy", "coral"),
    "害怕": ("uneasy", "coral"),
    "烦躁": ("uneasy", "coral"),
}

_ROUND_INSETS = {}


def _round_insets(r):
    r = max(0, int(r))
    cached = _ROUND_INSETS.get(r)
    if cached is not None:
        return cached
    vals = tuple(r - int(round(math.sqrt(max(0.0, r * r - (r - i - 0.5) ** 2)))) for i in range(r))
    _ROUND_INSETS[r] = vals
    return vals


def _clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def _sd_seg(px, py, ax, ay, bx, by):
    pax, pay = px - ax, py - ay
    bax, bay = bx - ax, by - ay
    denom = bax * bax + bay * bay
    h = _clamp((pax * bax + pay * bay) / denom) if denom > 1e-9 else 0.0
    return math.hypot(pax - bax * h, pay - bay * h)


def _sd_ellipse(px, py, cx, cy, rx, ry, ang=0.0):
    dx, dy = px - cx, py - cy
    c, s = math.cos(ang), math.sin(ang)
    ex = (dx * c + dy * s) / rx
    ey = (-dx * s + dy * c) / ry
    return (math.hypot(ex, ey) - 1.0) * min(rx, ry)


def _sd_arc(px, py, cx, cy, rx, ry, a0, a1):
    # Approximate distance to open elliptical arc sampled densely once during sprite bake
    steps = 10
    best = 1e9
    px0 = cx + rx * math.cos(a0)
    py0 = cy + ry * math.sin(a0)
    for i in range(1, steps + 1):
        t = a0 + (a1 - a0) * (i / steps)
        px1 = cx + rx * math.cos(t)
        py1 = cy + ry * math.sin(t)
        d = _sd_seg(px, py, px0, py0, px1, py1)
        if d < best:
            best = d
        px0, py0 = px1, py1
    return best


def _icon_alpha(name, u, v, species="cat"):
    """Analytical SDF coverage in normalized [0, 24] coordinates -> (fg_alpha, extra_color_key)."""
    if name == "paw":
        d = min(
            _sd_ellipse(u, v, 9.0, 6.8, 2.1, 2.8, -0.2),
            _sd_ellipse(u, v, 15.0, 6.8, 2.1, 2.8, 0.2),
            _sd_ellipse(u, v, 5.1, 11.4, 1.9, 2.5, -0.42),
            _sd_ellipse(u, v, 18.9, 11.4, 1.9, 2.5, 0.42),
            math.hypot(u - 12.0, v - 16.0) - 3.9,
            math.hypot(u - 9.4, v - 17.6) - 2.6,
            math.hypot(u - 14.6, v - 17.6) - 2.6,
        )
        return _clamp(0.5 - d * 1.4), None
    if name == "brand":
        # Viewfinder corners + amber paw + mint lens dot
        x, y = abs(u - 12.0), abs(v - 12.0)
        if x >= 6.4 and y >= 6.4:
            cd = abs(math.hypot(x - 6.4, y - 6.4) - 3.0) - 0.9
        else:
            cd = min(_sd_seg(x, y, 4.4, 9.4, 6.4, 9.4), _sd_seg(x, y, 9.4, 4.4, 9.4, 6.4)) - 0.9
        paw = min(
            _sd_ellipse(u, v, 9.8, 8.6, 1.45, 2.05, -0.18),
            _sd_ellipse(u, v, 14.2, 8.6, 1.45, 2.05, 0.18),
            _sd_ellipse(u, v, 7.0, 11.6, 1.35, 1.85, -0.42),
            _sd_ellipse(u, v, 17.0, 11.6, 1.35, 1.85, 0.42),
            math.hypot(u - 12.0, v - 15.0) - 3.2,
            math.hypot(u - 9.8, v - 16.4) - 2.1,
            math.hypot(u - 14.2, v - 16.4) - 2.1,
        )
        lens = math.hypot(u - 12.0, v - 15.2) - 1.85
        dot = math.hypot(u - 12.6, v - 14.6) - 0.85
        if dot < 0.35:
            return _clamp(0.5 - dot * 1.6), "mint"
        if lens < 0.35:
            return _clamp(0.5 - lens * 1.6), "bg"
        d = min(cd, paw)
        return _clamp(0.5 - d * 1.5), None
    if name == "bowl":
        d = min(
            _sd_seg(u, v, 3.5, 13.0, 20.5, 13.0),
            _sd_seg(u, v, 3.5, 13.0, 5.8, 19.2),
            _sd_seg(u, v, 20.5, 13.0, 18.2, 19.2),
            _sd_seg(u, v, 5.8, 19.2, 18.2, 19.2),
            _sd_seg(u, v, 6.0, 16.2, 18.0, 16.2),
            _sd_arc(u, v, 12.0, 13.0, 5.2, 4.2, math.pi, 2 * math.pi),
        ) - 1.05
        return _clamp(0.5 - d * 1.5), None
    if name == "drop":
        d = min(
            _sd_seg(u, v, 12.0, 3.8, 6.6, 13.2),
            _sd_seg(u, v, 12.0, 3.8, 17.4, 13.2),
            _sd_arc(u, v, 12.0, 14.5, 5.8, 5.8, -0.25, math.pi + 0.25),
            _sd_arc(u, v, 12.0, 14.5, 3.0, 3.0, 1.5, 2.9),
        ) - 1.05
        return _clamp(0.5 - d * 1.5), None
    if name == "sliders":
        d = min(
            _sd_seg(u, v, 4.0, 7.5, 13.0, 7.5),
            _sd_seg(u, v, 18.0, 7.5, 20.0, 7.5),
            abs(math.hypot(u - 15.5, v - 7.5) - 2.3),
            _sd_seg(u, v, 4.0, 16.5, 7.0, 16.5),
            _sd_seg(u, v, 12.0, 16.5, 20.0, 16.5),
            abs(math.hypot(u - 9.5, v - 16.5) - 2.3),
        ) - 1.05
        return _clamp(0.5 - d * 1.5), None
    if name == "back":
        d = min(_sd_seg(u, v, 14.8, 5.5, 8.2, 12.0), _sd_seg(u, v, 8.2, 12.0, 14.8, 18.5)) - 1.25
        return _clamp(0.5 - d * 1.5), None
    if name == "play":
        # Filled triangle (7,5) -> (19,12) -> (7,19)
        ax, ay, bx, by, cx, cy = 7.0, 5.2, 19.2, 12.0, 7.0, 18.8
        e0 = (bx - ax) * (v - ay) - (by - ay) * (u - ax)
        e1 = (cx - bx) * (v - by) - (cy - by) * (u - bx)
        e2 = (ax - cx) * (v - cy) - (ay - cy) * (u - cx)
        edge = min(_sd_seg(u, v, ax, ay, bx, by), _sd_seg(u, v, bx, by, cx, cy), _sd_seg(u, v, cx, cy, ax, ay))
        inside = e0 >= 0 and e1 >= 0 and e2 >= 0
        d = -edge if inside else edge
        return _clamp(0.5 - d * 1.5), None
    if name == "stop":
        qx = abs(u - 12.0) - 5.2
        qy = abs(v - 12.0) - 5.2
        d = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - 1.6
        return _clamp(0.5 - d * 1.5), None
    if name == "cat":
        d = min(
            _sd_seg(u, v, 5.2, 11.2, 5.2, 5.0),
            _sd_seg(u, v, 5.2, 5.0, 9.6, 8.0),
            _sd_seg(u, v, 18.8, 11.2, 18.8, 5.0),
            _sd_seg(u, v, 18.8, 5.0, 14.4, 8.0),
            _sd_seg(u, v, 9.6, 8.0, 14.4, 8.0),
            _sd_arc(u, v, 12.0, 13.0, 7.2, 6.4, -0.35, math.pi + 0.35),
            math.hypot(u - 9.4, v - 13.0) - 0.65,
            math.hypot(u - 14.6, v - 13.0) - 0.65,
            _sd_seg(u, v, 10.8, 15.8, 13.2, 15.8),
        ) - 0.95
        return _clamp(0.5 - d * 1.5), None
    if name == "dog":
        d = min(
            _sd_arc(u, v, 5.8, 9.2, 2.2, 3.8, 1.3, 4.9),
            _sd_arc(u, v, 18.2, 9.2, 2.2, 3.8, -1.75, 1.85),
            abs(_sd_ellipse(u, v, 12.0, 13.2, 6.2, 6.0)),
            math.hypot(u - 9.5, v - 12.6) - 0.65,
            math.hypot(u - 14.5, v - 12.6) - 0.65,
            _sd_arc(u, v, 12.0, 15.1, 1.6, 1.0, 0.2, math.pi - 0.2),
        ) - 0.95
        return _clamp(0.5 - d * 1.5), None
    if name.startswith("mood_"):
        kind = name[5:]
        head = abs(_sd_ellipse(u, v, 12.0, 13.6, 7.2, 6.2))
        if species == "dog":
            ears = min(
                _sd_arc(u, v, 5.6, 9.2, 2.2, 3.8, 1.6, 5.1),
                _sd_arc(u, v, 18.4, 9.2, 2.2, 3.8, -2.0, 1.6),
            )
        else:
            ears = min(
                _sd_seg(u, v, 5.4, 10.0, 4.9, 4.8),
                _sd_seg(u, v, 4.9, 4.8, 8.9, 7.4),
                _sd_seg(u, v, 18.6, 10.0, 19.1, 4.8),
                _sd_seg(u, v, 19.1, 4.8, 15.1, 7.4),
            )
        if kind == "relaxed":
            eyes = min(
                _sd_arc(u, v, 9.2, 13.0, 1.5, 1.2, math.pi + 0.25, 2 * math.pi - 0.25),
                _sd_arc(u, v, 14.8, 13.0, 1.5, 1.2, math.pi + 0.25, 2 * math.pi - 0.25),
            )
            mouth = _sd_arc(u, v, 12.0, 15.1, 2.0, 1.1, 0.2, math.pi - 0.2)
        elif kind == "excited":
            eyes = min(
                _sd_seg(u, v, 9.2, 11.2, 9.2, 14.4),
                _sd_seg(u, v, 7.6, 12.8, 10.8, 12.8),
                _sd_seg(u, v, 14.8, 11.2, 14.8, 14.4),
                _sd_seg(u, v, 13.2, 12.8, 16.4, 12.8),
            )
            mouth = _sd_arc(u, v, 12.0, 15.0, 2.4, 1.5, 0.15, math.pi - 0.15)
        elif kind == "uneasy":
            eyes = min(
                _sd_seg(u, v, 8.0, 11.8, 10.4, 12.8),
                _sd_seg(u, v, 16.0, 11.8, 13.6, 12.8),
                math.hypot(u - 9.2, v - 13.6) - 0.55,
                math.hypot(u - 14.8, v - 13.6) - 0.55,
            )
            mouth = _sd_arc(u, v, 12.0, 16.8, 2.0, 1.0, math.pi + 0.3, 2 * math.pi - 0.3)
        else:
            eyes = min(math.hypot(u - 9.2, v - 12.6) - 0.9, math.hypot(u - 14.8, v - 12.6) - 0.9)
            mouth = _sd_seg(u, v, 10.8, 15.8, 13.2, 15.8)
        d = min(head, ears, eyes, mouth) - 0.92
        return _clamp(0.5 - d * 1.5), None
    return 0.0, None


def label(value):
    return LABELS.get(value, "未确认")


def event_time(event):
    return dt.datetime.fromisoformat(event["start_at"]).astimezone(SHANGHAI).strftime("%H:%M:%S")


class Link(threading.Thread):
    """Touch, display and frame delivery must not wait for a network response."""

    def __init__(self, client, cache, health=None):
        super().__init__(daemon=True, name="pineacam-control")
        self.client, self.cache = client, cache
        self.commands = queue.Queue(maxsize=1)
        self.done = threading.Event()
        self.connected = self.busy = False
        self.health = health or {}
        self.result = None
        self.error = ""
        self.lease = False
        self.drop = threading.Event()
        self.feed = None
        if getattr(client, "paired", False):
            from client import MacFeed

            self.feed = MacFeed(self)
        self.start()

    def request(self, action, *args):
        if not self.busy:
            if action == "stop":
                self.lease = False
            self.busy = True
            self.error = ""
            self.commands.put_nowait((action, args))

    def run(self):
        next_check = 0
        with ExitStack() as files:
            while not self.done.is_set():
                try:
                    action, args = self.commands.get(timeout=0.08)
                except queue.Empty:
                    action, args = "", ()
                try:
                    if self.drop.is_set():
                        self.drop.clear()
                        self.client.stop()
                    if action == "start":
                        self.client.start(*args)
                        self.lease = not self.done.is_set()
                    elif action == "scene":
                        self.client.scene(*args)
                    elif action == "stop":
                        self.client.stop()
                        self.lease = False
                    elif action == "pets":
                        self.result = ("pets", self.client.pets())
                    elif action == "day":
                        data = self.client.pets(args[1])
                        events = self.client.events(*args)
                        self.result = ("day", (data, events))
                    elif action == "event":
                        self.result = ("event", self.client.event(*args))
                    elif action == "movie":
                        files.close()
                        path = files.enter_context(self.client.recording(args[0], self.cache))
                        self.result = ("movie", path)
                    elif action == "release":
                        files.close()
                    if action in ("start", "stop", "scene", "health") or time.monotonic() >= next_check:
                        health = self.client.health()
                        self.health = health
                        # Health checks never grant permission to send a frame.
                        if self.client.session != health.get("session_id"):
                            self.lease = False
                        self.client.session = health.get("session_id")
                        if self.client.session and self.lease:
                            self.client.poll()
                        if not self.client.session:
                            self.lease = False
                        if not self.connected:
                            self.error = ""
                        self.connected = True
                        next_check = time.monotonic() + (0.65 if self.client.session else 2)
                except Exception as err:
                    self.connected = False
                    if self.lease:
                        self.lease = False
                        self.drop.set()
                    self.error = (
                        "设备凭证已失效"
                        if getattr(err, "status", None) == 401
                        else "请启动 Mac 本地模型"
                        if self.feed
                        else "连接异常，请重试"
                    )
                    next_check = time.monotonic() + 2
                    print(
                        "Gateway",
                        action or "poll",
                        type(err).__name__,
                        getattr(err, "status", ""),
                        flush=True,
                    )
                finally:
                    if action:
                        self.busy = False
        if self.lease or self.drop.is_set() or self.client.session:
            with suppress(Exception):
                self.client.stop()

    def close(self):
        self.done.set()
        if self.feed:
            self.feed.join(timeout=0.3)
        self.join(timeout=4)


class Playback:
    def __init__(self, video, path):
        self.frames = None
        try:
            import av
        except ImportError:
            self.decoder = video.Decoder(path)
        else:
            # This AX630C firmware's native decoder skips the last frame at EOF.
            self.decoder = av.open(path)
            self.frames = self.decoder.decode(video=0)
        self.frame = None
        self.preview = None
        self.paused = self.ended = False
        self.next_frame = time.monotonic()
        self.elapsed = 0.0

    def read(self):
        now = time.monotonic()
        if self.paused or self.ended or now < self.next_frame:
            return self.frame
        if self.frames is None:
            context = self.decoder.decode_video()
            if not context:
                self.ended = True
                return self.frame
            raw = context.image()
            delay = context.duration_us() / 1_000_000
        else:
            raw = next(self.frames, None)
            if raw is None:
                self.ended = True
                return self.frame
            delay = float((raw.duration or 0) * raw.time_base)
        if raw is not None:
            self.frame = raw
            self.preview = None
        if not 0 < delay < 2:
            delay = 1 / 12
        self.elapsed += delay
        self.next_frame = max(now, self.next_frame + delay)
        return self.frame

    def picture(self, image):
        frame = self.read()
        if frame is None:
            return None
        if self.preview is None:
            if self.frames is not None:
                pixels = frame.to_ndarray(width=440, height=330, format="rgb24")
                self.preview = image.from_bytes(440, 330, image.Format.FMT_RGB888, pixels.tobytes())
            elif hasattr(frame, "format") and frame.format() == image.Format.FMT_YUV420SP:
                # AX630C returns NV12. This firmware has no direct conversion to RGB888.
                import cv2
                import numpy as np

                width, height = frame.width(), frame.height()
                yuv = np.frombuffer(frame.to_bytes(), dtype=np.uint8).reshape(height * 3 // 2, width)
                pixels = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_NV12)
                pixels = cv2.resize(pixels, (440, 330))
                self.preview = image.from_bytes(440, 330, image.Format.FMT_RGB888, pixels.tobytes())
            else:
                self.preview = frame.to_format(image.Format.FMT_RGB888).resize(440, 330)
        return self.preview

    def toggle(self):
        if self.ended:
            self.decoder.seek(0)
            if self.frames is not None:
                self.frames = self.decoder.decode(video=0)
            self.frame = self.preview = None
            self.ended = self.paused = False
            self.elapsed = 0
        else:
            self.paused = not self.paused
        self.next_frame = time.monotonic()

    def close(self):
        if self.frames is not None:
            self.decoder.close()
            self.frames = None
        self.decoder = self.frame = self.preview = None


class Terminal:
    def __init__(self, image, video, link, font, modes=None):
        self.modes = modes
        self.image, self.video, self.link, self.font = image, video, link, font
        self.rgb = dict(PALETTE)
        self.colors = {k: image.Color.from_rgb(*v) for k, v in self.rgb.items()}
        self.bg = self.colors["bg"]
        self.card = self.colors["card"]
        self.card_hi = self.colors["card_hi"]
        self.line = self.colors["line"]
        self.amber = self.colors["amber"]
        self.amber_ink = self.colors["amber_ink"]
        self.mint = self.colors["mint"]
        self.white = self.colors["white"]
        self.muted = self.colors["muted"]
        self.water = self.colors["water"]
        self.coral = self.colors["coral"]
        self._color_rgb = {id(c): self.rgb[k] for k, c in self.colors.items()}
        self._fonts = self._probe_fonts()
        self._rgba_ok = self._probe_rgba()
        self._sprites = OrderedDict()
        self._pills = OrderedDict()
        self._text_sizes = {}
        self.buttons = []
        self.page = "home"
        self.index = self.offset = 0
        self.pressed = self.exit = False
        self.pets = []
        self.day = self.pet_id = self.event = self.player = None
        self.refresh_at = 0
        self.touch_count = 0
        self.scene_enabled = False
        self.last_mac_result = None
        if self.modes:
            self.modes.bind(self)

    def _probe_fonts(self):
        fonts = {"md": self.font, "sm": self.font, "lg": self.font}
        try:
            probe = self.image.Image(8, 8)
            for key, name in (("sm", "pet_sm"), ("lg", "pet_lg")):
                with suppress(Exception):
                    probe.draw_string(0, 0, "A", self.white, font=name)
                    fonts[key] = name
        except Exception:
            pass
        return fonts

    def _probe_rgba(self):
        try:
            fmt = getattr(self.image.Format, "FMT_RGBA8888", None)
            if fmt is None:
                return False
            dst = self.image.Image(4, 4)
            dst.draw_rect(0, 0, 4, 4, self.bg, thickness=-1)
            src = self.image.from_bytes(4, 4, fmt, bytes([255, 186, 105, 128] * 16))
            dst.draw_image(0, 0, src)
            if hasattr(dst, "get_pixel"):
                px = dst.get_pixel(1, 1)
                if isinstance(px, (tuple, list)) and len(px) >= 3:
                    return 60 <= px[0] <= 210
            return True
        except Exception:
            return False

    def _to_rgb(self, color, default="bg"):
        if isinstance(color, tuple) and len(color) == 3:
            return color
        return self._color_rgb.get(id(color), self.rgb[default])

    def _to_color(self, color):
        if isinstance(color, tuple) and len(color) == 3:
            return self.image.Color.from_rgb(*color)
        return color

    def text(self, x, y, value, color=None, size="md"):
        font = self._fonts.get(size, self.font)
        self.canvas.draw_string(int(x), int(y), str(value), self._to_color(color) if color is not None else self.white, font=font)

    def _glass_pill(self, w, h, r, fill_rgb, border_rgb, alpha=214):
        key = (w, h, r, fill_rgb, border_rgb, alpha)
        img = self._pills.get(key)
        if img is not None:
            self._pills.move_to_end(key)
            return img
        buf = bytearray(w * h * 4)
        insets = _round_insets(r)
        fr, fg, fb = fill_rgb
        br, bg_, bb = border_rgb if border_rgb else fill_rgb
        ba = min(255, alpha + 26)
        for row in range(h):
            dx = insets[row] if row < r else (insets[h - 1 - row] if row >= h - r else 0)
            x0, x1 = dx, w - dx
            if x1 <= x0:
                continue
            is_edge = row == 0 or row == h - 1
            base = row * w * 4
            if border_rgb and not is_edge:
                prev_dx = insets[row - 1] if row - 1 < r else (insets[h - row] if row - 1 >= h - r else 0)
                next_dx = insets[row + 1] if row + 1 < r else (insets[h - 2 - row] if row + 1 >= h - r else 0)
                edge_w = max(1, abs(prev_dx - dx), abs(next_dx - dx))
            else:
                edge_w = 1
            for col in range(x0, x1):
                i = base + col * 4
                if border_rgb and (is_edge or col < x0 + edge_w or col >= x1 - edge_w):
                    buf[i], buf[i + 1], buf[i + 2], buf[i + 3] = br, bg_, bb, ba
                else:
                    buf[i], buf[i + 1], buf[i + 2], buf[i + 3] = fr, fg, fb, alpha
        img = self.image.from_bytes(w, h, self.image.Format.FMT_RGBA8888, bytes(buf))
        self._pills[key] = img
        if len(self._pills) > 40:
            self._pills.popitem(last=False)
        return img

    def panel(self, x, y, w, h, color, r=0, border=None, glass=False):
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w <= 0 or h <= 0:
            return
        r = max(0, min(int(r), w // 2, h // 2))
        if glass and self._rgba_ok and w * h <= 640 * 120:
            fill_rgb = self._to_rgb(color, "bg")
            border_rgb = self._to_rgb(border, "line") if border is not None else None
            self.canvas.draw_image(x, y, self._glass_pill(w, h, r, fill_rgb, border_rgb))
            return
        col = self._to_color(color)
        if r <= 1:
            self.canvas.draw_rect(x, y, w, h, col, thickness=-1)
            if border is not None:
                self.canvas.draw_rect(x, y, w, h, self._to_color(border), thickness=1)
            return
        insets = _round_insets(r)
        if h > 2 * r:
            self.canvas.draw_rect(x, y + r, w, h - 2 * r, col, thickness=-1)
        for i, dx in enumerate(insets):
            span = w - 2 * dx
            if span > 0:
                self.canvas.draw_rect(x + dx, y + i, span, 1, col, thickness=-1)
                self.canvas.draw_rect(x + dx, y + h - 1 - i, span, 1, col, thickness=-1)
        if border is not None:
            bcol = self._to_color(border)
            d0 = insets[0]
            self.canvas.draw_line(x + d0, y, x + w - 1 - d0, y, bcol, thickness=1)
            self.canvas.draw_line(x + d0, y + h - 1, x + w - 1 - d0, y + h - 1, bcol, thickness=1)
            self.canvas.draw_line(x, y + r - 1, x, y + h - r, bcol, thickness=1)
            self.canvas.draw_line(x + w - 1, y + r - 1, x + w - 1, y + h - r, bcol, thickness=1)
            for i in range(r - 1):
                dx0, dx1 = insets[i], insets[i + 1]
                self.canvas.draw_line(x + dx0, y + i, x + dx1, y + i + 1, bcol, thickness=1)
                self.canvas.draw_line(x + w - 1 - dx0, y + i, x + w - 1 - dx1, y + i + 1, bcol, thickness=1)
                self.canvas.draw_line(x + dx0, y + h - 1 - i, x + dx1, y + h - 2 - i, bcol, thickness=1)
                self.canvas.draw_line(
                    x + w - 1 - dx0, y + h - 1 - i, x + w - 1 - dx1, y + h - 2 - i, bcol, thickness=1
                )

    def icon(self, name, x, y, size=20, color=None, bg=None, species="cat"):
        size = int(size)
        fg_rgb = self._to_rgb(color, "amber") if color is not None else self.rgb["amber"]
        use_rgba = bg is None and self._rgba_ok
        bg_rgb = self._to_rgb(bg, "card") if bg is not None else self.rgb["bg"]
        key = (name, size, fg_rgb, None if use_rgba else bg_rgb, species)
        sprite = self._sprites.get(key)
        if sprite is None:
            ss = 2
            buf = bytearray(size * size * (4 if use_rgba else 3))
            inv = 24.0 / size
            for py in range(size):
                for px in range(size):
                    acc_r = acc_g = acc_b = acc_a = 0.0
                    for sy in range(ss):
                        for sx in range(ss):
                            u = (px + (sx + 0.5) / ss) * inv
                            v = (py + (sy + 0.5) / ss) * inv
                            cov, alt = _icon_alpha(name, u, v, species)
                            if cov > 0.0:
                                cr, cg, cb = self.rgb[alt] if alt else fg_rgb
                                acc_r += cr * cov
                                acc_g += cg * cov
                                acc_b += cb * cov
                                acc_a += cov
                    a = acc_a / (ss * ss)
                    idx = (py * size + px) * (4 if use_rgba else 3)
                    if use_rgba:
                        if a > 1e-4:
                            buf[idx] = int(_clamp(acc_r / acc_a, 0, 255))
                            buf[idx + 1] = int(_clamp(acc_g / acc_a, 0, 255))
                            buf[idx + 2] = int(_clamp(acc_b / acc_a, 0, 255))
                            buf[idx + 3] = int(_clamp(a * 255, 0, 255))
                    else:
                        br, bg_, bb = bg_rgb
                        if a > 1e-4:
                            fr = acc_r / acc_a
                            fg = acc_g / acc_a
                            fb = acc_b / acc_a
                            buf[idx] = int(_clamp(br * (1 - a) + fr * a, 0, 255))
                            buf[idx + 1] = int(_clamp(bg_ * (1 - a) + fg * a, 0, 255))
                            buf[idx + 2] = int(_clamp(bb * (1 - a) + fb * a, 0, 255))
                        else:
                            buf[idx], buf[idx + 1], buf[idx + 2] = br, bg_, bb
            fmt = self.image.Format.FMT_RGBA8888 if use_rgba else self.image.Format.FMT_RGB888
            sprite = self.image.from_bytes(size, size, fmt, bytes(buf))
            self._sprites[key] = sprite
            if len(self._sprites) > 96:
                self._sprites.popitem(last=False)
        else:
            self._sprites.move_to_end(key)
        self.canvas.draw_image(int(x), int(y), sprite)

    def mood_for(self, emotion):
        entry = MOOD_MAP.get(emotion)
        if not entry:
            return None, self.muted
        kind, key = entry
        return kind, self.colors[key]

    def progress_bar(self, x, y, w, h, ratio, fill=None, track=None):
        ratio = _clamp(float(ratio), 0.0, 1.0)
        r = max(2, h // 2)
        self.panel(x, y, w, h, track or self.bg, r=r)
        fw = int(round(w * ratio))
        if fw >= h:
            self.panel(x, y, fw, h, fill or self.amber, r=r)
        elif fw > 0:
            self.panel(x, y, fw, h, fill or self.amber, r=max(1, fw // 2))

    def pet_box(self, x, y, w, h, species="cat", badge="", color=None):
        """Draw a rounded species-aware tracking frame (cat ears / dog ears)."""
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w < 18 or h < 18:
            return
        if color is None:
            color = self.amber if species == "cat" else self.water if species == "dog" else self.mint
        col = self._to_color(color)
        r = max(4, min(14, w // 6, h // 6))
        insets = _round_insets(r)
        d0 = insets[0]
        self.canvas.draw_line(x + d0, y, x + w - 1 - d0, y, col, thickness=2)
        self.canvas.draw_line(x + d0, y + h - 1, x + w - 1 - d0, y + h - 1, col, thickness=2)
        self.canvas.draw_line(x, y + r - 1, x, y + h - r, col, thickness=2)
        self.canvas.draw_line(x + w - 1, y + r - 1, x + w - 1, y + h - r, col, thickness=2)
        for i in range(r - 1):
            dx0, dx1 = insets[i], insets[i + 1]
            self.canvas.draw_line(x + dx0, y + i, x + dx1, y + i + 1, col, thickness=2)
            self.canvas.draw_line(x + w - 1 - dx0, y + i, x + w - 1 - dx1, y + i + 1, col, thickness=2)
            self.canvas.draw_line(x + dx0, y + h - 1 - i, x + dx1, y + h - 2 - i, col, thickness=2)
            self.canvas.draw_line(
                x + w - 1 - dx0, y + h - 1 - i, x + w - 1 - dx1, y + h - 2 - i, col, thickness=2
            )
        if w >= 66 and y >= 16 and species in ("cat", "dog"):
            ear_w = min(20, max(12, w // 9))
            ear_h = min(12, max(8, ear_w * 3 // 5))
            lx = x + r + 4
            rx = min(x + w - r - ear_w - 4, lx + ear_w + max(10, ear_w))
            if rx > lx + ear_w:
                for ex in (lx, rx):
                    if species == "cat":
                        self.canvas.draw_line(ex, y, ex + ear_w // 2, y - ear_h, col, thickness=2)
                        self.canvas.draw_line(ex + ear_w // 2, y - ear_h, ex + ear_w, y, col, thickness=2)
                    else:
                        mid = ex + ear_w // 2
                        q = ear_w // 4
                        self.canvas.draw_line(ex, y, ex + q, y - ear_h + 2, col, thickness=2)
                        self.canvas.draw_line(ex + q, y - ear_h + 2, mid, y - ear_h, col, thickness=2)
                        self.canvas.draw_line(mid, y - ear_h, ex + ear_w - q, y - ear_h + 2, col, thickness=2)
                        self.canvas.draw_line(ex + ear_w - q, y - ear_h + 2, ex + ear_w, y, col, thickness=2)
        if badge:
            bw = max(32, min(140, 16 + len(str(badge)) * 13))
            bh = 26
            bx = max(4, min(x + w - bw - 4, 636 - bw))
            by = max(58, y - bh // 2) if y >= 72 else y + 6
            self.panel(bx, by, bw, bh, col, r=13)
            self.text(bx + 9, by + 4, badge, self.amber_ink, size="sm")

    def draw_header(self, title, icon=None, show_back=True, show_home=True):
        self.panel(0, 0, 640, 62, self.bg)
        self.canvas.draw_line(0, 61, 639, 61, self.line, thickness=1)
        if show_back:
            self.button(12, 10, 86, 42, "返回", "back", r=21, icon="back", size="sm")
        tx = 112 if show_back else 18
        if icon:
            self.icon(icon, tx, 20, size=20, color=self.amber, bg=self.bg)
            tx += 28
        self.text(tx, 18, title, self.white, size="md")
        if show_home:
            self.button(544, 10, 84, 42, "首页", "home", r=21, border=self.amber, size="sm")

    def text_size(self, value, size="md"):
        key = (str(value), size)
        cached = self._text_sizes.get(key)
        if cached is not None:
            return cached
        font = self._fonts.get(size, self.font)
        fh = 19 if size == "sm" else (27 if size == "lg" else 24)
        res = (len(key[0]) * (17 if size == "sm" else 22), fh)
        if hasattr(self.image, "string_size"):
            with suppress(Exception):
                s = self.image.string_size(key[0], font=font)
                res = (int(s.width()), int(s.height()))
        if len(self._text_sizes) > 256:
            self._text_sizes.clear()
        self._text_sizes[key] = res
        return res

    def button(
        self,
        x,
        y,
        w,
        h,
        title,
        action,
        *args,
        primary=False,
        r=14,
        icon=None,
        glass=False,
        danger=False,
        size="md",
        border=None,
        icon_color=None,
    ):
        fill = self.amber if primary else (self.bg if glass else self.card)
        bcol = border if border is not None else (None if primary else (self.coral if danger else self.line))
        self.panel(x, y, w, h, fill, r=r, border=bcol, glass=glass)
        tcol = self.amber_ink if primary else self.white
        ic_size = (18 if size == "sm" else 20) if icon else 0
        gap = 7 if (icon and title) else 0
        tw, th = self.text_size(title, size) if title else (0, 0)
        content_w = ic_size + gap + tw
        cur_x = x + max(10, (w - content_w) // 2)
        if icon:
            ic_col = icon_color or (self.amber_ink if primary else (self.coral if danger else self.amber))
            ic_bg = None if glass else fill
            self.icon(icon, cur_x, y + (h - ic_size) // 2, size=ic_size, color=ic_col, bg=ic_bg)
            cur_x += ic_size + gap
        if title:
            self.text(cur_x, y + (h - th) // 2, title, tcol, size=size)
        self.buttons.append((x, y, w, h, action, args))

    def tap(self, x, y, pressed):
        down, self.pressed = pressed and not self.pressed, pressed
        if not down:
            return
        self.touch_count += 1
        for left, top, width, height, action, args in reversed(self.buttons):
            if left <= x < left + width and top <= y < top + height:
                print("Touch", action, x, y, flush=True)
                if action == "target_photo":
                    args = (x / 640, y / 480)
                elif action == "zone_center":
                    args = (x, y)
                self.go(action, *args)
                return

    def go(self, action, *args):
        if action == "exit":
            self.exit = True
            return
        if self.modes and self.modes.profiles.handle(self, action, args):
            return
        if self.link and self.link.busy and action not in ("home", "back", "settings", "profiles"):
            return
        if self.modes and self.modes.handle(self, action, args):
            return
        elif action == "scene" and self.link:
            if self.link.client.session:
                self.link.request("scene", not self.scene_enabled)
            else:
                self.scene_enabled = not self.scene_enabled
        elif action == "start" and self.link:
            self.link.request("start", self.scene_enabled)
        elif action == "home":
            if self.player:
                self.player.close()
                self.player = None
                self.link.request("release")
            self.page = "home"
        elif action == "pause":
            self.player.toggle()
        elif action == "back":
            if self.player:
                self.player.close()
                self.player = None
                self.link.request("release")
                self.page = "event"
            elif self.page == "event":
                self.go("day", self.pet_id, self.day, self.events["page"])
            elif self.page == "day":
                self.link.request("pets")
            else:
                self.page = "home"
        elif action == "more":
            self.offset += 2
        elif action == "list":
            self.index = args[0]
        elif action == "day":
            self.pet_id, selected, page = args
            self.day = selected or self.link.health.get("date")
            if not self.day:
                self.link.error = "请等待设备连接"
                return
            self.link.request("day", self.pet_id, self.day, page)
        elif action == "date":
            day = dt.date.fromisoformat(self.day) + dt.timedelta(days=args[0])
            self.go("day", self.pet_id, day.isoformat(), 1)
        elif self.link:
            if action == "pets":
                self.index = 0
            self.link.request(action, *args)

    def update(self):
        if not self.link:
            return
        result = self.link.result
        if result:
            self.link.result = None
            page, value = result
            if page == "pets":
                self.pets = value["pets"] + [
                    {"pet_id": "unassigned", "name": "身份未确认", "total": value["unassigned_count"]}
                ]
            elif page == "day":
                data, self.events = value
                self.profile = next((p for p in data["pets"] if p["pet_id"] == self.pet_id), None)
            elif page == "event":
                self.event = value
            elif page == "movie":
                try:
                    self.player = Playback(self.video, value)
                except Exception as err:
                    self.movie_error(err)
                    return
            self.page = page
            self.refresh_at = time.monotonic() + 3
        if not self.link.busy and time.monotonic() > self.refresh_at:
            if self.page == "day":
                self.go("day", self.pet_id, self.day, self.events["page"])
            elif self.page == "event" and self.event["clip_status"] in ("recording", "pending"):
                self.go("event", self.event["id"])
            self.refresh_at = time.monotonic() + 3

    def movie_error(self, error):
        if self.player:
            self.player.close()
        self.player = None
        self.page = "event"
        self.link.request("release")
        self.link.error = "录像解码失败"
        print("Playback", type(error).__name__, flush=True)

    def draw(self, frame):
        self.update()
        self.buttons.clear()
        if self.page == "home":
            self.canvas = frame
            self.live()
        else:
            self.canvas = self.image.Image(640, 480)
            self.panel(0, 0, 640, 480, self.bg)
            self.panel(0, 0, 640, 62, self.bg)
            self.canvas.draw_line(0, 61, 639, 61, self.line, thickness=1)
            self.button(12, 10, 86, 42, "返回", "back", r=21, icon="back", size="sm")
            self.button(544, 10, 84, 42, "首页", "home", r=21, border=self.amber, size="sm")
            if self.page == "pets":
                self.directory()
            elif self.page == "day":
                self.daily()
            elif self.page == "event":
                self.details()
            elif self.page == "movie":
                self.movie()
            elif self.page == "settings":
                self.modes.settings(self)
            elif self.page == "zone":
                self.modes.pick_zone(self, frame)
            elif self.page == "consent":
                self.modes.confirm(self)
            elif self.page == "observation":
                self.modes.detail(self)
            elif self.page == "decisions":
                self.modes.decisions(self)
            elif self.page == "recent":
                self.modes.recent(self)
            elif self.page == "digest":
                self.modes.digest(self)
            elif self.page == "evidence":
                self.modes.event_detail(self)
            elif self.modes:
                self.modes.profiles.draw(self, frame)
        if (
            self.link
            and self.link.error
            and (not self.modes or self.modes.mode == "mac")
            and self.page in ("home", "pets", "day", "event", "movie")
        ):
            self.panel(120, 68, 400, 42, self.card, r=21, border=self.coral, glass=self.page == "home")
            self.text(146, 80, self.link.error, self.coral, size="sm")
        return self.canvas

    def checkbox(self, checked, title, action, x=346, y=10, w=110, h=42, glass=False):
        fill = self.amber if checked else (self.bg if glass else self.card)
        bcol = None if checked else self.line
        self.panel(x, y, w, h, fill, r=h // 2, border=bcol, glass=glass and not checked)
        dot_y = y + (h - 14) // 2
        self.panel(x + 11, dot_y, 14, 14, self.amber_ink if checked else self.line, r=7)
        if checked:
            self.panel(x + 15, dot_y + 4, 6, 6, self.amber, r=3)
        self.text(x + 31, y + (h - 17) // 2, title, self.amber_ink if checked else self.white, size="sm")
        self.buttons.append((x, y, w, h, action, ()))

    def live_topbar(self, status_text, *, connected=True, show_scene=False, scene_checked=False, scene_action="scene"):
        """Direction D floating full-screen top pill bar in Direction C palette."""
        self.button(10, 10, 62, 42, "退出", "exit", r=21, glass=True, size="sm")
        # Floating Brand + Status Pill
        pill_w = 248 if not show_scene else 218
        self.panel(78, 10, pill_w, 42, self.bg, r=21, border=self.line, glass=True)
        self.icon("brand", 86, 18, size=26, color=self.amber, bg=None if self._rgba_ok else self.bg)
        self.panel(118, 27, 8, 8, self.mint if connected else self.amber, r=4)
        self.text(132, 21, status_text[:10], self.white if connected else self.muted, size="sm")
        if show_scene:
            self.checkbox(scene_checked, "自由解读", scene_action, x=336, y=10, w=110, h=42, glass=True)
        if self.modes:
            self.button(452, 10, 84, 42, "设置", "settings", r=21, icon="sliders", glass=True, size="sm")
            self.button(542, 10, 88, 42, "档案", "profiles", r=21, icon="paw", glass=True, border=self.amber, size="sm")
        else:
            self.button(542, 10, 88, 42, "档案", "pets", r=21, icon="paw", glass=True, border=self.amber, size="sm")

    def live_dock_message(self, line1, line2="", *, icon_name="paw", icon_color=None, species="cat"):
        self.panel(10, 402, 486, 68, self.bg, r=22, border=self.line, glass=True)
        self.icon(
            icon_name,
            22,
            420 if not line2 else 418,
            size=30 if icon_name.startswith("mood_") else 24,
            color=icon_color or self.amber,
            bg=None if self._rgba_ok else self.bg,
            species=species,
        )
        tx = 60 if icon_name.startswith("mood_") else 56
        if line2:
            self.text(tx, 412, line1, self.white, size="sm")
            self.text(tx, 439, line2, self.muted, size="sm")
        else:
            self.text(tx, 425, line1, self.white, size="sm")

    def live(self):
        if self.modes:
            if self.modes.mode != "mac" or self.modes.pet_mode:
                self.modes.live(self)
                return
            if not self.link or not self.link.connected:
                self.live_topbar(
                    "正在连接 Mac" if self.link else "Mac 未配对",
                    connected=False,
                    show_scene=True,
                    scene_checked=self.scene_enabled,
                )
                self.live_dock_message(
                    "Mac 本地模型 · " + ("正在连接" if self.link else "未配对"),
                    "请在 Mac 启动本地模型或切换本机检测",
                )
                self.button(504, 402, 126, 68, "检查", "check", r=34, primary=True, size="md")
                return
        if not self.link or not self.link.connected:
            self.live_topbar("本机预览", connected=False)
            self.live_dock_message("等待连接" if self.link else "本机画面预览")
            return
        status = self.link.client.current()
        active = bool(self.link.client.session)
        history = self.link.health["source"] == "replay"
        if history:
            self.live_topbar("样片演示", connected=True)
            self.live_dock_message("选择档案和日期回看已保存的样片", icon_name="paw", icon_color=self.water)
            self.button(504, 402, 126, 68, "记录", "pets", r=34, primary=True, icon="paw")
            return
        if active and status:
            self.scene_enabled = status["scene_mode"]
        # A stale Mac response must never put an old rectangle on a new camera frame.
        # Retain only the last bottom card, scoped to this session and interpretation mode.
        session = (self.link.client.session, self.scene_enabled)
        if not active or (self.last_mac_result and self.last_mac_result[0] != session):
            self.last_mac_result = None
        retained = False
        if active and (not status or status["analysis_status"] != "error"):
            text_or_pets = status and (
                status["scene_text"] if self.scene_enabled else status["subjects"]
            )
            age = status and status.get("recognition_age_ms")
            fresh = text_or_pets and (age is None or age < status["recognition_ttl_ms"])
            if fresh:
                self.last_mac_result = (
                    session,
                    dict(status, subjects=[dict(s) for s in status["subjects"]]),
                )
            elif self.last_mac_result:
                retained = True
                status = self.last_mac_result[1]
                self.panel(558, 354, 72, 36, self.bg, r=18, border=self.line, glass=True)
                self.text(576, 363, "上条", self.muted, size="sm")
        subjects = status["subjects"] if active and status else []
        self.live_topbar(
            "Mac 本地",
            connected=True,
            show_scene=True,
            scene_checked=self.scene_enabled,
        )
        # Floating Bottom-Right Start/Stop Action Pill
        if self.link.busy:
            self.button(504, 402, 126, 68, "稍候", "stop" if active else "start", r=34, glass=True)
        elif active:
            self.button(504, 402, 126, 68, "停止", "stop", r=34, icon="stop", danger=True, glass=True)
        else:
            self.button(504, 402, 126, 68, "观察", "start", r=34, icon="play", primary=True)

        if self.scene_enabled:
            if not active:
                text = "点「观察」解读眼前的画面"
            elif not status or status["status"] != "live":
                text = "等待新画面"
            elif status["analysis_status"] == "error":
                text = "场景识别暂不可用，请重新勾选"
            else:
                text = status["scene_text"] or "正在理解画面…"
            self.live_dock_message(text[:22], text[22:44], icon_name="mood_attentive", icon_color=self.amber)
            return
        if not subjects:
            sub = "仅识别身份" if not self.link.health["model"] else ""
            self.live_dock_message("等待宠物出现" if active else "准备观察", sub)
            return
        if self.offset >= len(subjects):
            self.offset = 0
        visible = subjects[self.offset : self.offset + 2]
        card_w = 486 if len(visible) == 1 else 238
        for i, item in enumerate(visible):
            x = 10 + i * 248
            sp = item.get("species") or "cat"
            accent = self.amber if sp == "cat" else self.water if sp == "dog" else self.mint
            name = (item.get("name") or "身份未确认")[:7]
            if len(subjects) > 1:
                number = str(self.offset + i + 1)
                if not retained:
                    self.outline(status, item, number)
                title = number + " " + name
            else:
                if not retained:
                    self.outline(status, item, name)
                title = name
            self.panel(x, 402, card_w, 68, self.bg, r=34, border=accent, glass=True)
            self.icon(sp if sp in ("cat", "dog") else "paw", x + 14, 422, size=26, color=accent, bg=None if self._rgba_ok else self.bg)
            self.text(x + 48, 412, title, self.white, size="md")
            pending = item.get("state") in ("candidate", "confirming", "uncertain")
            caption = "行为待确认" if pending else label(item["behavior"])
            emo = item.get("emotion", "unknown")
            if not status["model_ready"]:
                caption = "仅识别身份"
            elif not pending and emo != "unknown":
                caption += " · " + label(emo)
            self.text(x + 48, 442, caption, accent if not pending else self.muted, size="sm")
            mood_key, mood_col = self.mood_for(emo)
            if mood_key and not pending:
                self.icon(
                    "mood_" + mood_key,
                    x + card_w - 46,
                    419,
                    size=32,
                    color=mood_col,
                    bg=None if self._rgba_ok else self.bg,
                    species=sp if sp in ("cat", "dog") else "cat",
                )
            self.buttons.append((x, 402, card_w, 68, "day", (item.get("pet_id") or "unassigned", None, 1)))
        if len(subjects) > 2:
            self.button(544, 352, 86, 40, "下页", "more", r=20, glass=True, size="sm")

    def outline(self, state, subject, badge):
        width, height = state["result_frame_width"], state["result_frame_height"]
        box = subject.get("bbox_xyxy")
        if not box or not width or not height:
            return
        left, top, right, bottom = box
        x = max(4, round(left * 640 / width))
        y = max(58, round(top * 480 / height))
        w = min(636, round(right * 640 / width)) - x
        h = min(394, round(bottom * 480 / height)) - y
        if w >= 34 and h >= 34:
            self.pet_box(x, y, w, h, species=subject.get("species") or "cat", badge=badge)

    def directory(self):
        self.icon("paw", 112, 20, size=20, color=self.amber, bg=self.bg)
        self.text(140, 18, "宠物档案", self.white)
        if self.modes:
            self.button(398, 10, 134, 42, "新建档案", "create", primary=True, r=21, size="sm")
        for i, pet in enumerate(self.pets[self.index : self.index + 6]):
            x, y = 14 + (i % 2) * 310, 78 + (i // 2) * 106
            manage = bool(
                self.modes and self.link and self.link.client.paired and pet["pet_id"] != "unassigned"
            )
            sp = pet.get("species", "unknown")
            accent = self.amber if sp == "cat" else self.water if sp == "dog" else self.muted
            card_w = 216 if manage else 300
            self.button(x, y, card_w, 94, "", "day", pet["pet_id"], None, 1, r=18)
            self.icon(sp if sp in ("cat", "dog") else "paw", x + 14, y + 18, size=26, color=accent, bg=self.card)
            self.text(x + 48, y + 15, pet["name"][:7], self.white)
            self.text(x + 48, y + 54, f"今日 {pet['total']} 条", self.muted, size="sm")
            if manage:
                self.button(x + 224, y, 76, 94, "管理", "mac_profile", pet, r=18, size="sm")
        if self.index:
            self.button(14, 412, 114, 52, "上一页", "list", self.index - 6, r=18, size="sm")
        if len(self.pets) > self.index + 6:
            self.button(512, 412, 114, 52, "下一页", "list", self.index + 6, r=18, size="sm")

    def daily(self):
        name = (self.profile["name"] if self.profile else "身份未确认")[:6]
        sp = self.profile.get("species", "cat") if self.profile else "unknown"
        accent = self.amber if sp == "cat" else self.water if sp == "dog" else self.muted
        self.icon(sp if sp in ("cat", "dog") else "paw", 108, 20, size=20, color=accent, bg=self.bg)
        self.text(134, 18, name, self.white)
        self.button(278, 10, 70, 42, "前日", "date", -1, r=21, size="sm")
        self.text(358, 21, self.day[5:], self.white, size="sm")
        if self.day < self.link.health["date"]:
            self.button(434, 10, 70, 42, "后日", "date", 1, r=21, size="sm")
        if self.profile:
            for i, key in enumerate(("eating", "drinking")):
                number = self.profile[key]
                sx = 14 + i * 310
                col = self.water if i else self.amber
                self.panel(sx, 74, 300, 86, self.card, r=18, border=col)
                self.icon("drop" if i else "bowl", sx + 14, 86, size=20, color=col, bg=self.card)
                self.text(sx + 40, 86, label(key), col, size="sm")
                self.text(sx + 216, 82, f"{number['count']} 次", self.white)
                ratio = min(1.0, max(0.16 if number["count"] else 0.0, number["count"] * 0.22 + number["seconds"] / 1500.0))
                self.progress_bar(sx + 14, 117, 272, 8, ratio, fill=col, track=self.bg)
                self.text(sx + 14, 133, f"累计 {number['seconds']:.1f} 秒", self.muted, size="sm")
        top_meta = 172 if self.profile else 78
        self.text(16, top_meta, f"观察记录 · {self.events['total']} 条", self.muted, size="sm")
        list_y = top_meta + 28
        for i, e in enumerate(self.events["items"]):
            y = list_y + 68 * i
            beh = e["behavior"]
            sym_ic = "bowl" if beh == "eating" else "drop" if beh == "drinking" else "paw"
            sym_col = self.amber if beh == "eating" else self.water if beh == "drinking" else self.mint
            self.button(14, y, 612, 60, "", "event", e["id"], r=16)
            self.panel(24, y + 11, 38, 38, self.bg, r=12)
            self.icon(sym_ic, 33, y + 20, size=20, color=sym_col, bg=self.bg)
            self.text(74, y + 20, event_time(e), self.muted, size="sm")
            self.text(184, y + 18, label(beh), self.white)
            self.text(294, y + 20, f"{e['duration_seconds']:.1f} 秒", self.white, size="sm")
            self.panel(496, y + 14, 114, 32, self.bg, r=16)
            self.text(514, y + 21, label(e["status"]), sym_col, size="sm")
        page = self.events["page"]
        if page > 1:
            self.button(14, 416, 120, 48, "上一页", "day", self.pet_id, self.day, page - 1, r=20, size="sm")
        if page < self.events["pages"]:
            self.button(506, 416, 120, 48, "下一页", "day", self.pet_id, self.day, page + 1, r=20, size="sm")

    def details(self):
        e = self.event
        self.text(112, 18, (e["name"] or "身份未确认")[:6] + " · " + event_time(e), self.white)
        beh = e["behavior"]
        sym_ic = "bowl" if beh == "eating" else "drop" if beh == "drinking" else "paw"
        sym_col = self.amber if beh == "eating" else self.water if beh == "drinking" else self.mint
        self.panel(16, 76, 46, 46, self.card, r=14, border=sym_col)
        self.icon(sym_ic, 28, 88, size=22, color=sym_col, bg=self.card)
        self.text(74, 78, f"{label(beh)}  {e['duration_seconds']:.1f} 秒", self.white)
        self.text(74, 105, label(e["status"]), self.muted, size="sm")
        mood_key, mood_col = self.mood_for(e.get("emotion"))
        if mood_key:
            self.panel(482, 78, 142, 42, self.card, r=21, border=self.line)
            self.icon("mood_" + mood_key, 492, 84, size=30, color=mood_col, bg=self.card, species=e.get("species", "cat"))
            self.text(532, 90, label(e["emotion"]), mood_col, size="sm")
        # Unified evidence card
        self.panel(16, 136, 608, 240, self.card, r=18, border=self.line)
        self.text(32, 150, "行为依据", self.amber, size="sm")
        val1 = e["behavior_evidence"] or "暂无明确线索"
        self.text(32, 178, val1[:25], self.white)
        if len(val1) > 25:
            self.text(32, 206, val1[25:49] + ("…" if len(val1) > 49 else ""), self.white)
        self.canvas.draw_line(32, 250, 608, 250, self.line, thickness=1)
        self.text(32, 264, "状态推测 · " + label(e["emotion"]), self.mint, size="sm")
        val2 = e["emotion_evidence"] or "暂无明确线索"
        self.text(32, 292, val2[:25], self.white)
        if len(val2) > 25:
            self.text(32, 320, val2[25:49] + ("…" if len(val2) > 49 else ""), self.white)
        if e["uncertain_ranges"]:
            self.text(20, 412, "含待确认片段", self.amber, size="sm")
        if e["playable"]:
            self.button(
                286 if e["uncertain_ranges"] else 16,
                396,
                338 if e["uncertain_ranges"] else 608,
                64,
                "播放录像" if e["clip_complete"] else "播放已有片段",
                "movie",
                e["id"],
                primary=True,
                r=20,
                icon="play",
            )
        else:
            self.button(
                286 if e["uncertain_ranges"] else 16,
                396,
                338 if e["uncertain_ranges"] else 608,
                64,
                "刷新录像状态",
                "event",
                e["id"],
                r=20,
            )

    def movie(self):
        self.text(
            112, 18, "回放 · " + (self.event["name"] or "身份未确认")[:6] + " · " + event_time(self.event), self.white
        )
        try:
            frame = self.player.picture(self.image)
            if frame is not None:
                self.canvas.draw_image(100, 70, frame)
            title = "重播" if self.player.ended else ("播放" if self.player.paused else "暂停")
            ic = "play" if (self.player.ended or self.player.paused) else "stop"
            self.button(248, 410, 144, 54, title, "pause", primary=True, r=27, icon=ic)
            self.text(422, 426, f"{int(self.player.elapsed)} 秒", self.muted, size="sm")
        except Exception as err:
            self.movie_error(err)
