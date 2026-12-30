# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-612f8963c35ed194
"""On-device detection, optional pet observations and general scene descriptions."""

import http.client
import json
import os
import ssl
import threading
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from edge import LocalObserver, observation_runtime, prepare_fast_models
from journal import Journal, wall_time
from linked import LinkedObserver
from profiles import Profiles, display_name, load_portrait

LABELS = (  # noqa: SIM905
    "人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 红绿灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 "
    "大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪板 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 "
    "酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 "
    "餐桌 马桶 电视 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷"
).split()
NAMES = {"mac": "Mac 本地模型", "edge": "本机检测", "remote": "私有服务器"}
MODEL = "minicpm-v-4.7-35b-a3b-int4"
WEIGHT = Path("/root/models/yolo11n.mud")

REASONS = {
    "warming_up": "等连续帧",
    "below_threshold": "相似度不足",
    "ambiguous_match": "档案相近",
    "ambiguous_overlap": "目标重叠",
    "identity_conflict": "身份冲突",
    "coat_color_mismatch": "毛色不符",
    "insufficient_support": "证据不足",
    "no_gallery": "尚未建档",
    "no_night_gallery": "无夜视档",
    "species_unsupported": "无该类档案",
    "position": "位置未对上",
    "no_detection": "未定位",
    "skipped": "本帧未比对",
}


def identity_reason(reason):
    return REASONS.get(reason, "未确认")


def identity_title(name, evidence):
    prefix = {"track": "跟踪", "body_detail": "局部", "learned_view": "补充"}.get(evidence)
    return f"{prefix} {name}" if prefix and name else name


def age_label(seconds):
    if seconds < 1:
        return "刚刚"
    if seconds < 60:
        return f"{int(seconds)}秒前"
    if seconds < 3600:
        return f"{int(seconds // 60)}分前"
    return f"{int(seconds // 3600)}时前"


class Pairing:
    """Only an individual revocable gateway credential is stored here."""

    def __init__(self, folder):
        cfg = folder / "pairing.json"
        if cfg.is_symlink() or not cfg.is_file() or cfg.stat().st_mode & 0o077:
            raise ValueError("设备尚未配对")
        value = json.loads(cfg.read_text())
        url = urlsplit(value["url"])
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path not in ("", "/")
        ):
            raise ValueError("网关地址无效")
        self.host, self.port = url.hostname, url.port or 443
        self.token = value["device_token"]
        if not isinstance(self.token, str) or not 32 <= len(self.token) <= 128:
            raise ValueError("设备凭证错误")
        cert = folder / "gateway.pem"
        self.ctx = ssl.create_default_context(cafile=str(cert) if cert.is_file() else None)

    def observe(self, packet):
        return self.request(packet, pets=True)

    def features(self, body, *, cancelled=None):
        if self.request(capabilities=True).get("v2_features") is not True:
            raise ValueError("私有服务器未启用辅助建档")
        if cancelled is not None and cancelled.is_set():
            return None
        return self.request(body, features=True)

    def request(self, jpeg=None, *, pets=False, features=False, capabilities=False):
        connection = http.client.HTTPSConnection(
            self.host, self.port, timeout=52 if pets else 36 if features else 4 if capabilities else 18,
            context=self.ctx,
        )
        headers = {"Authorization": "Bearer " + self.token}
        try:
            if jpeg is None:
                connection.request("GET", "/api/device/pairing", headers=headers)
            elif features:
                from v2_features import REPLY_LIMIT, ROUTE

                headers["Content-Type"] = "application/octet-stream"
                connection.request("POST", "/api/device/" + ROUTE, jpeg, headers)
            elif pets:
                headers["Content-Type"] = "application/octet-stream"
                connection.request("POST", "/api/device/pet-observation", jpeg, headers)
            else:
                headers["Content-Type"] = "image/jpeg"
                connection.request("POST", "/api/device/scene-frame", jpeg, headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise OSError("网关请求未通过")
                if features:
                    data = response.read(REPLY_LIMIT + 1)
                    if len(data) > REPLY_LIMIT:
                        raise ValueError("辅助建档数据过大")
                    return json.loads(data)
                reply = json.loads(response.read(16384 if pets else 4096))
                if reply.get("model") != MODEL:
                    raise ValueError("模型不匹配")
                if pets:
                    return reply
                if jpeg is None:
                    if reply.get("service") != "pineacam-scene":
                        raise ValueError("网关不匹配")
                    return reply if capabilities else "已连接"
                line = reply["text"]
                if not isinstance(line, str) or not line.strip():
                    raise ValueError("描述为空")
                return " ".join(line.split())[:47]
        finally:
            connection.close()


class Modes:
    def __init__(self, folder, mac=False):
        self.folder = folder
        self.mac = mac
        self.profiles = Profiles(folder)
        self.use_identity = False
        self.link_identity = False
        self.remote_pets = False
        self.mac_pets = False
        self.records = Journal(folder)
        self.review_images = []
        self.review_item = None
        self.digest_label, self.digest_page = "drinking", 0
        self.recent_label = None
        self.zone = self.draft_zone = None
        self.retain = False
        self.selected_card = None
        self.decision_page = 0
        self.card_page = self.record_page = 0
        self.align_faces = False
        self.show_hints = True
        self.observer = None
        self.retired = []
        self.ui = None
        self.preferred = "mac" if mac else "remote"
        self.scene = True
        self.consent_action = ""
        self.sent = self.sent_bytes = 0
        self.interval = 5
        self.mode = "mac" if mac else "edge"
        self.preferences = folder / "preferences.json"
        self.remote = None
        self.note = ""
        self.active = False
        self.all_objects = False
        self.boxes = []
        self.detector = None
        self.caption = ""
        self.worker = None
        self.generation = 0
        self.next_at = 0
        with suppress(ValueError, KeyError, TypeError, OSError, AttributeError):
            self.remote = Pairing(folder)
        try:
            cfg = json.loads(self.preferences.read_text())
            if cfg.get("seconds") in (3, 5, 10):
                self.interval = cfg["seconds"]
            if not mac and cfg.get("mode") in ("mac", "remote"):
                self.mode = cfg["mode"]
            if cfg.get("preferred") in ("remote", "mac"):
                self.preferred = cfg["preferred"]
            self.scene = cfg.get("scene", True) is True
            self.all_objects = cfg.get("all_objects") is True
            self.use_identity = self.profiles.offline and cfg.get("use_identity") is True
            self.link_identity = self.profiles.offline and cfg.get("link_identity") is True
            self.remote_pets = cfg.get("remote_pets") is True
            self.mac_pets = cfg.get("mac_pets") is True
            self.align_faces = cfg.get("align_faces") is True
            self.show_hints = cfg.get("show_hints", True) is True
            zone = cfg.get("zone")
            if (isinstance(zone, list) and len(zone) == 3 and zone[0] in ("饮水区", "饭碗区")
                    and all(type(n) is int for n in zone[1:]) and 0 <= zone[1] <= 320
                    and 0 <= zone[2] <= 240):
                self.zone = tuple(zone)
        except (ValueError, AttributeError, OSError):
            pass
        if (
            not self.align_faces
            and (self.use_identity if self.mode == "edge" else self.link_identity)
            and any(r.get("local") and r["species"] == "cat" for r in self.profiles.rows)
        ):
            threading.Thread(
                target=prepare_fast_models, args=(folder,), name="verify-local-models", daemon=True
            ).start()

    @property
    def pet_mode(self):
        return (self.mode == "remote" and self.remote_pets) or (
            self.mode == "mac" and not self.mac and self.mac_pets
        )

    def bind(self, ui):
        self.ui = ui
        if self.mode == "mac":
            if self.mac:
                return
            ui.scene_enabled = self.scene
            if not ui.link:
                from client import DeviceClient
                from terminal import Link

                try:
                    ui.link = Link(DeviceClient.mac(self.folder), str(self.folder))
                except (ValueError, KeyError, TypeError, AttributeError, OSError):
                    self.note = "需要先配对 Mac"

    def select(self, ui, mode):
        if self.active or (
            ui.link
            and (ui.link.busy or ui.link.lease or (ui.link.connected and ui.link.client.session))
        ):
            self.note = "请先停止观察，再切换推理方式"
            return False
        if mode == "remote" and not self.remote:
            try:
                self.remote = Pairing(self.folder)
            except (ValueError, KeyError, OSError, TypeError, AttributeError):
                self.note = "需要先配对私有网关"
                return False
        if mode != "mac" and ui.link and not self.mac:
            ui.link.done.set()
            ui.link = None
        self.stop()
        self.note = ""
        self.mode = mode
        if mode != "edge":
            self.preferred = mode
        self.bind(ui)
        self.save()
        return True

    def save(self):
        try:
            temp = self.preferences.with_suffix(".tmp")
            temp.write_text(
                json.dumps(
                    dict(
                        seconds=self.interval,
                        zone=self.zone,
                        mode=self.mode,
                        all_objects=self.all_objects,
                        use_identity=self.use_identity,
                        link_identity=self.link_identity,
                        remote_pets=self.remote_pets,
                        mac_pets=self.mac_pets,
                        align_faces=self.align_faces,
                        show_hints=self.show_hints,
                        preferred=self.preferred,
                        scene=self.scene,
                    )
                )
            )
            os.chmod(temp, 0o600)
            temp.replace(self.preferences)
        except OSError:
            self.note = "设置仅本次有效"

    def stop(self):
        self.retired = [task for task in self.retired if task.is_alive()]
        if self.observer:
            self.observer.stop()
            self.retired.append(self.observer)
            self.observer = None
        self.generation += 1
        self.selected_card = None
        self.card_page = 0
        self.active = False
        self.caption = ""
        self.boxes = []
        self.detector = None
        self.next_at = 0

    def shutdown(self):
        self.stop()
        self.profiles.discard()
        if self.profiles.worker:
            self.profiles.cancelled.set()
        deadline = time.monotonic() + 8
        for task in self.retired:
            task.join(timeout=max(0, deadline - time.monotonic()))
        if self.profiles.worker:
            self.profiles.worker.join(timeout=8)

    def start(self, consent=False):
        if (self.mode == "remote" or self.pet_mode) and not consent:
            return
        if self.mode == "remote" and not self.remote:
            return
        self.stop()
        if self.pet_mode:
            if self.mode == "mac" and not self.mac_ready():
                self.note = "请先连接空闲的 Mac 本地模型"
                return
            rows = (
                [dict(row) for row in self.profiles.rows if row.get("local")]
                if self.link_identity
                else []
            )
            if self.link_identity and not rows:
                self.note = "请先建档，或取消勾选猫狗身份识别"
                return
            client = self.remote if self.mode == "remote" else self.ui.link.client
            self.observer = LinkedObserver(self.folder, rows, self.align_faces, client, self.records,
                                           zone=self.zone, retain=self.retain and bool(rows))
            self.retain = False
        elif self.mode == "edge" and self.use_identity:
            if not any(r.get("local") for r in self.profiles.rows):
                self.note = "请先在档案中拍照或录视频建档"
                return
            self.observer = LocalObserver(self.folder, self.profiles.rows, align_faces=self.align_faces,
                                          zone=self.zone)
        self.active = True

    def mac_ready(self):
        link = self.ui.link
        return (
            link
            and link.connected
            and link.client.paired
            and not (link.lease or link.client.session or link.busy)
        )

    def _submit(self, jpeg):
        if self.worker and self.worker.is_alive():
            return
        generation = self.generation

        def work():
            try:
                if generation != self.generation:
                    return
                answer = self.remote.request(jpeg)
                if self.generation != generation:
                    return
                if jpeg is None:
                    self.note = "网关配对正常"
                else:
                    self.sent += 1
                    self.sent_bytes += len(jpeg)
                    self.caption = answer
                    print("Server caption characters", len(answer), flush=True)
            except Exception as exc:
                if self.generation == generation:
                    print("Server", type(exc).__name__, flush=True)
                    if jpeg is None:
                        self.note = "配对或网络异常"
                    else:
                        self.stop()
                        self.note = "连接中断，已停止上传"

        self.worker = threading.Thread(target=work, daemon=True, name="scene-frame")
        self.worker.start()

    def step(self, frame):
        if self.ui:
            self.profiles.step(self.ui, frame)
            if self.mode == "mac" and not self.pet_mode:
                if self.ui.link and self.ui.link.feed:
                    feed = self.ui.link.feed
                    feed.submit(frame)
                    self.sent, self.sent_bytes = feed.sent, feed.sent_bytes
                return
        now = time.monotonic()
        if not self.active or now < self.next_at:
            return
        try:
            if self.pet_mode:
                task = self.observer
                self.sent, self.sent_bytes = task.sent, task.sent_bytes
                if task.error:
                    self.note = task.status
                    self.stop()
                    if self.ui:
                        self.ui.page = "home"
                else:
                    task.publish(frame)
            elif self.mode == "remote":
                if self.worker and self.worker.is_alive():
                    return
                jpg = bytes(frame.to_jpeg(quality=82).to_bytes())
                if not 4 <= len(jpg) <= 512 * 1024:
                    raise ValueError("帧大小异常")
                self.next_at = now + self.interval
                self._submit(jpg)
            elif self.mode == "edge" and self.observer:
                if self.observer.error:
                    self.note = self.observer.status
                    self.stop()
                else:
                    self.observer.publish(frame)
            elif self.mode == "edge":
                from maix import nn

                if self.detector is None:
                    self.detector = nn.YOLO11(model=str(WEIGHT), dual_buff=False)
                self.next_at = now + 0.2
                objects = self.detector.detect(frame)
                self.boxes = [
                    (o.x, o.y, o.w, o.h, LABELS[o.class_id])
                    for o in objects
                    if 0 <= o.class_id < len(LABELS) and (self.all_objects or o.class_id in (15, 16))
                ]
                counts = Counter(box[4] for box in self.boxes)
                self.caption = "  ".join(
                    name + (" ×" + str(n) if n > 1 else "") for name, n in counts.items()
                )
        except Exception as exc:
            print("Board inference", type(exc).__name__, flush=True)
            self.stop()
            self.note = "处理失败，已停止观察"

    def choose(self, ui, choice):
        if self.mode not in ("remote", "mac") or (
            self.mode == "mac" and (self.mac or (ui.link and (ui.link.lease or ui.link.client.session)))
        ):
            self.note = "请先停止观察"
            return
        self.stop()
        self.note = ""
        if self.mode == "remote":
            self.remote_pets = choice == "pets"
        else:
            self.mac_pets = choice == "pets"
            self.scene = ui.scene_enabled = choice == "scene"
        self.save()

    def handle(self, ui, action, args):
        if action in ("home", "back", "begin", "settings"):
            self.retain = False
            self.review_images = []
            self.review_item = None
        if action == "settings":
            if self.mode == "remote" or self.pet_mode:
                self.stop()
            self.note = ""
            ui.page = "settings"
        elif action == "zone" and not self.active:
            self.draft_zone = self.zone or ("饮水区", 160, 120)
            ui.page = "zone"
        elif ui.page == "zone" and action == "zone_center":
            self.draft_zone = (self.draft_zone[0], min(320, max(0, args[0] - 160)),
                               min(240, max(0, args[1] - 120)))
        elif ui.page == "zone" and action == "zone_kind":
            self.draft_zone = (args[0], *self.draft_zone[1:])
        elif ui.page == "zone" and action in ("zone_apply", "zone_full", "back"):
            if action != "back":
                self.zone = self.draft_zone if action == "zone_apply" else None
                self.save()
            ui.page = "home"
        elif action == "choice":
            self.choose(ui, args[0])
        elif action == "pet_preview" and not self.active:
            if self.mode == "remote" or self.select(ui, self.preferred):
                self.choose(ui, "pets")
            else:
                ui.page = "settings"
        elif action == "link_identity" and self.pet_mode:
            self.stop()
            self.link_identity = not self.link_identity
            self.note = ""
            self.save()
        elif action == "linked_profile":
            if self.select(ui, "remote"):
                self.link_identity = True
                self.choose(ui, "pets")
                ui.page = "home"
            else:
                self.profiles.message = self.note
        elif action == "card" and self.active and self.pet_mode:
            self.selected_card = args[0]
            ui.page = "observation"
        elif action == "card_page":
            self.card_page = 1 - self.card_page
        elif action == "decisions" and self.pet_mode and self.active and self.link_identity:
            self.decision_page = args[0]
            ui.page = "decisions"
        elif action == "digest":
            self.digest_label, self.digest_page = args
            ui.page = "digest"
        elif action == "back" and ui.page == "digest":
            ui.page = "profiles"
        elif action == "digest_pet" and ui.page == "digest":
            self.profiles.open_profile(ui, args[0])
            self.record_page = 0
            self.recent_label = self.digest_label
            ui.page = "recent"
        elif action == "recent":
            if ui.page != "recent":
                self.recent_label = None
            self.record_page = args[0]
            ui.page = "recent"
        elif action == "retain" and ui.page == "consent" and self.pet_mode and self.link_identity:
            self.retain = not self.retain
        elif action == "evidence" and ui.page == "recent":
            self.review_item = args[0]
            self.review_images = [load_portrait(p, 186, 138) for p in self.records.pictures(args[0])]
            ui.page = "evidence"
        elif action == "back" and ui.page == "evidence":
            ui.page = "recent"
        elif action == "back" and ui.page == "recent":
            ui.page = "digest" if self.recent_label else "profile"
        elif action in ("back", "home") and ui.page in ("consent", "observation", "decisions"):
            self.selected_card = None
            self.consent_action = ""
            ui.page = "home"
        elif action == "pick":
            self.select(ui, args[0])
        elif action == "interpret":
            self.stop()
            if self.mode == "remote" or self.pet_mode:
                self.choose(ui, "scene" if self.pet_mode else "pets")
            else:
                self.scene = True
                if not self.select(ui, self.preferred):
                    ui.page = "settings"
                elif not self.mac or self.mode == "remote":
                    self.choose(ui, "scene")
                else:
                    ui.scene_enabled = True
        elif action == "scene" and self.mode == "mac" and not self.mac:
            if ui.link and ui.link.client.session:
                if ui.scene_enabled:
                    self.consent_action = "switch"
                    ui.page = "consent"
                else:
                    self.scene = True
                    self.save()
                    ui.link.request("scene", True)
            else:
                self.choose(ui, "pets" if ui.scene_enabled else "scene")
        elif action == "start" and self.mode == "mac" and not self.mac:
            self.consent_action = "mac"
            ui.page = "consent"
        elif action == "rate":
            self.interval = args[0]
            self.save()
        elif action == "check":
            if self.mode == "mac":
                self.bind(ui)
                if ui.link:
                    self.note = ""
                    ui.link.request("health")
            elif self.mode == "remote" and self.remote and not self.active:
                self.note = "正在检查连接"
                self._submit(None)
        elif action == "toggle_hints":
            self.show_hints = not self.show_hints
            self.note = ""
            self.save()
        elif action == "align_faces":
            self.stop()
            self.note = ""
            self.align_faces = args[0]
            self.save()
        elif action in ("objects", "identity"):
            self.stop()
            self.note = ""
            self.use_identity = action == "identity" and not self.use_identity
            self.all_objects = action == "objects" and bool(args[0])
            self.boxes = []
            self.caption = ""
            self.next_at = 0
            self.save()
        elif action == "begin":
            self.note = ""
            if (
                self.pet_mode
                and self.link_identity
                and not any(r.get("local") for r in self.profiles.rows)
            ):
                self.note = "请先建档，或取消勾选猫狗身份识别"
            elif self.pet_mode and self.mode == "mac":
                if self.mac_ready():
                    self.consent_action = "mac_pets"
                    ui.page = "consent"
                else:
                    self.note = "请先连接空闲的 Mac 本地模型"
                    ui.page = "settings"
            elif self.mode == "remote":
                if not self.remote:
                    self.note = "需要先配对私有网关"
                    ui.page = "settings"
                else:
                    self.consent_action = "remote"
                    ui.page = "consent"
            else:
                self.start()
        elif action == "consent" and ui.page == "consent":
            if (self.consent_action == "remote" and self.mode == "remote") or (
                self.consent_action == "mac_pets" and self.mode == "mac" and self.pet_mode
            ):
                self.start(consent=True)
            elif self.mode == "mac" and ui.link and ui.link.connected:
                if self.consent_action == "switch":
                    self.scene = False
                    self.save()
                    ui.link.request("scene", False)
                elif self.consent_action == "mac":
                    ui.link.request("start", ui.scene_enabled)
            self.consent_action = ""
            ui.page = "home"
        elif action == "end":
            self.stop()
            if ui.page in ("observation", "decisions"):
                ui.page = "home"
        else:
            return False
        return True

    def pick_zone(self, ui, frame):
        ui.buttons.clear()
        ui.canvas = frame
        label, x, y = self.draft_zone
        ui.buttons.append((0, 0, 640, 480, "zone_center", ()))
        ui.canvas.draw_rect(x, y, 320, 240, ui.water if label == "饮水区" else ui.amber, thickness=3)
        ui.button(12, 10, 92, 46, "返回", "back", r=21, size="sm", glass=True)
        ui.panel(120, 10, 506, 46, ui.bg, r=21, glass=True)
        ui.text(140, 24, "点选设备位置，只观察框内的宠物", ui.white, size="sm")
        for i, name in enumerate(("饮水区", "饭碗区")):
            ui.button(12 + i * 152, 410, 144, 58, name, "zone_kind", name, primary=name == label, r=20)
        ui.button(316, 410, 144, 58, "恢复全景", "zone_full", r=20, size="sm")
        ui.button(468, 410, 160, 58, "确定", "zone_apply", primary=True, r=20)

    def settings(self, ui):
        ui.icon("sliders", 112, 20, size=20, color=ui.amber, bg=ui.bg)
        ui.text(138, 18, "推理设置", ui.white)
        if self.active or (ui.link and ui.link.lease):
            ui.button(
                408,
                10,
                124,
                42,
                "停止观察",
                "end" if self.active else "stop",
                r=21,
                danger=True,
                icon="stop",
                size="sm",
            )
        ui.text(16, 72, "推理算力来源", ui.muted, size="sm")
        for i, mode in enumerate(("edge", "mac", "remote")):
            ui.button(
                14 + i * 206,
                96,
                198,
                64,
                NAMES[mode],
                "pick",
                mode,
                primary=self.mode == mode,
                r=16,
            )
        status = ""
        if self.mode == "edge":
            ui.text(16, 174, "离线检测，画面留在设备上", ui.muted, size="sm")
            for i, all_objects in enumerate((False, True)):
                ui.button(
                    14 + i * 206,
                    206,
                    198,
                    56,
                    "全部物体" if all_objects else "仅看猫狗",
                    "objects",
                    all_objects,
                    primary=not self.use_identity and all_objects == self.all_objects,
                    r=16,
                )
            if self.profiles.offline:
                ui.button(
                    426,
                    170,
                    198,
                    48,
                    "疑似提示 · " + ("开" if self.show_hints else "关"),
                    "toggle_hints",
                    primary=self.show_hints,
                    r=16,
                    size="sm",
                )
                ui.checkbox(self.use_identity, "猫狗身份识别", "identity", 426, 224, 198, h=46)
                ui.text(16, 304, "猫脸识别模式", ui.muted, size="sm")
                for i, title in enumerate(("快速 V2", "完整 V2")):
                    ui.button(
                        220 + i * 206,
                        290,
                        198,
                        56,
                        title,
                        "align_faces",
                        bool(i),
                        primary=self.align_faces == bool(i),
                        r=16,
                    )
                status = (
                    "完整模式含关键点对齐，单猫约 1 分钟"
                    if self.align_faces
                    else "快速模式跳过对齐，适合日常观察"
                )
            else:
                status = "自由解读可选 Mac 或私有服务器"
        else:
            remote = self.mode == "remote"
            ui.text(16, 174, "观察任务模式", ui.muted, size="sm")
            if remote or not self.mac:
                ui.button(14, 198, 198, 54, "宠物观察", "choice", "pets", primary=self.pet_mode, r=16)
                ui.button(
                    220,
                    198,
                    198,
                    54,
                    "自由解读",
                    "choice",
                    "scene",
                    primary=not self.pet_mode and (remote or ui.scene_enabled),
                    r=16,
                )
                if not remote:
                    ui.button(
                        426,
                        198,
                        198,
                        54,
                        "Mac 录像",
                        "choice",
                        "record",
                        primary=not self.pet_mode and not ui.scene_enabled,
                        r=16,
                    )
            else:
                ui.text(16, 208, "Mac 临时联调", ui.amber)
            if self.pet_mode:
                ui.panel(14, 264, 612, 62, ui.card, r=16, border=ui.line)
                ui.icon("paw", 28, 285, size=20, color=ui.amber, bg=ui.card)
                ui.checkbox(self.link_identity, "猫狗身份识别", "link_identity", 56, 273, 184, h=44)
                ui.text(
                    256,
                    286,
                    ("本机档案 · 完整 V2" if self.align_faces else "本机档案 · 快速 V2")
                    if self.link_identity
                    else "只看行为和情绪",
                    ui.mint if self.link_identity else ui.muted,
                    size="sm",
                )
            elif remote:
                ui.text(16, 284, "解读间隔", ui.muted, size="sm")
                for index, secs in enumerate((3, 5, 10)):
                    ui.button(
                        172 + index * 132,
                        268,
                        120,
                        54,
                        str(secs) + " 秒",
                        "rate",
                        secs,
                        primary=secs == self.interval,
                        r=16,
                    )
            else:
                ui.text(
                    16,
                    282,
                    "在 Mac 保存事件与录像，使用 Mac 档案"
                    if not ui.scene_enabled
                    else "通过局域网解读当前画面",
                    ui.muted,
                    size="sm",
                )
            ui.panel(14, 338, 612, 58, ui.card, r=16, border=ui.line)
            ok_conn = bool(self.remote if remote else (ui.link and ui.link.connected))
            ui.panel(28, 362, 10, 10, ui.mint if ok_conn else ui.amber, r=5)
            ui.text(48, 357, "MiniCPM-V 4.7 35B" if remote else "MiniCPM-V 4.7 1B", ui.white, size="sm")
            ui.button(468, 346, 146, 42, "检查连接", "check", r=21, size="sm")
            if remote:
                status = "已配对私有网关" if self.remote else "需要先配对私有网关"
            elif ui.link:
                status = "已连接 Mac" if ui.link.connected else ui.link.error or "正在连接 Mac"
            else:
                status = "需要先配对 Mac"
        ui.panel(14, 410, 612, 54, ui.card, r=16, border=ui.line)
        ui.text(28, 427, self.note or status, ui.water, size="sm")

    def confirm(self, ui):
        ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
        ui.panel(20, 82, 600, 260, ui.card, r=20, border=ui.line)
        if self.pet_mode:
            remote = self.mode == "remote"
            ui.text(140, 18, NAMES[self.mode], ui.white)
            ui.text(40, 104, "身份与行为" if self.link_identity else "宠物行为与情绪", ui.amber)
            ui.text(40, 146, self.remote.host if remote else ui.link.client.host, ui.water, size="sm")
            scene = self.zone[0] if self.zone else "全景"
            ui.text(40, 194, f"{scene} · 每组发送最多 4 帧无声画面", ui.white)
            ui.text(
                40,
                238,
                "名字和特征保留在松果上" if self.link_identity else "不读取身份特征，不关联宠物档案",
                ui.mint,
            )
            if self.link_identity:
                ui.checkbox(self.retain, "本机保存事件与关键帧，最多 7 天", "retain", 38, 278, 560, h=48)
            else:
                ui.text(40, 286, "不保存录像，停止观察后不再发送", ui.muted, size="sm")
        elif self.mode == "remote":
            ui.text(140, 18, "私有服务器", ui.white)
            ui.text(40, 106, "自由解读 · MiniCPM-V 4.7 35B", ui.amber)
            ui.text(40, 150, self.remote.host, ui.water, size="sm")
            ui.text(40, 208, f"每 {self.interval} 秒最多发送一帧，不含音频", ui.white)
            ui.text(40, 262, "停止观察后不再发送", ui.muted, size="sm")
        else:
            scene = ui.scene_enabled and self.consent_action != "switch"
            ui.text(140, 18, "Mac 本地模型", ui.white)
            ui.text(40, 106, "自由解读" if scene else "宠物观察", ui.amber)
            ui.text(40, 150, ui.link.client.host, ui.water, size="sm")
            ui.text(40, 208, "通过局域网发送无声画面，停止后断开", ui.white)
            ui.text(
                40,
                262,
                "只做实时解读，不保存画面" if scene else "在 Mac 保留事件记录及对应录像",
                ui.muted,
                size="sm",
            )
        ui.button(20, 368, 206, 70, "取消", "home", r=22)
        ui.button(242, 368, 378, 70, "仅本次允许并开始", "consent", primary=True, r=22, icon="play")

    def live(self, ui):
        remote = self.mode == "remote"
        if self.pet_mode:
            mode_tag = "私有 · 35B" if remote else "Mac · 1B"
        elif remote:
            mode_tag = "私有 · 35B"
        elif self.use_identity:
            mode_tag = "本机 · 完整V2" if self.align_faces else "本机 · 快速V2"
        elif self.all_objects:
            mode_tag = "本机 · 全物"
        else:
            mode_tag = "本机 · 猫狗"
        ui.live_topbar(
            mode_tag,
            connected=True,
            show_scene=True,
            scene_checked=remote and not self.pet_mode,
            scene_action="interpret",
        )
        if self.active:
            ui.button(504, 402, 126, 68, "停止", "end", r=34, icon="stop", danger=True, glass=True)
        else:
            ui.button(504, 402, 126, 68, "观察", "begin", r=34, icon="play", primary=True)
        if self.pet_mode or (self.mode == "edge" and self.use_identity):
            if self.zone:
                label, x, y = self.zone
                ui.canvas.draw_rect(x, y, 320, 240, ui.water if label == "饮水区" else ui.amber, thickness=2)
            if not self.active:
                ui.button(12, 60, 152, 42, self.zone[0] if self.zone else "定点观察", "zone",
                          r=20, glass=True, size="sm")
        if self.pet_mode:
            self.cards(ui)
            return
        if not self.active and not self.mac:
            ui.button(486, 60, 144, 40, "宠物观察", "pet_preview", r=20, icon="paw", glass=True, size="sm")
        for x, y, w, h, lbl in self.boxes[:6]:
            x0, y0 = max(x, 4), max(y, 58)
            bw, bh = min(x + w, 636) - x0, min(y + h, 394) - y0
            if bw > 18 and bh > 18:
                sp = "cat" if lbl == "猫" else "dog" if lbl == "狗" else "other"
                ui.pet_box(x0, y0, bw, bh, species=sp, badge=lbl)
        if self.active and self.observer:
            self.identities(ui)
            return
        if not self.active:
            text = self.note or (
                "点「观察」解读眼前的画面"
                if remote
                else "准备识别本机档案"
                if self.use_identity
                else "准备检测物体"
                if self.all_objects
                else "准备检测猫狗"
            )
        elif remote:
            text = self.caption or "正在理解画面…"
        else:
            text = self.caption or ("暂未检测到物体" if self.all_objects else "等待猫狗出现")
        ui.live_dock_message(
            text[:22],
            text[22:44],
            icon_name="mood_attentive" if remote else "paw",
            icon_color=ui.amber,
        )

    def live_boxes(self, ui, now, top):
        tracks = self.observer.tracks
        if not tracks:
            return
        for spot in tracks.live(now):
            x1, y1, x2, y2 = map(round, spot.box)
            if self.zone:
                _, left, upper = self.zone
                x1, y1, x2, y2 = (left + x1 // 2, upper + y1 // 2,
                                  left + x2 // 2, upper + y2 // 2)
            x, y = max(4, x1), max(top, y1)
            w, h = min(636, x2) - x, min(394, y2) - y
            if w > 18 and h > 18:
                sp = spot.trail.species
                color = (ui.amber if sp == "cat" else ui.water) if spot.trail.label else ui.muted
                ui.pet_box(x, y, w, h, species=sp, badge=spot.trail.label or "", color=color)

    def identities(self, ui):
        now = time.monotonic()
        self.live_boxes(ui, now, 58)
        current = {sp: sample for sp, sample in self.observer.results.copy().items()
                   if now - sample[1] <= 8 and now - sample[0] <= (90 if self.align_faces else 15)}
        if not current:
            ui.live_dock_message(self.observer.status, icon_name="paw", icon_color=ui.amber)
            return
        subjects = [row for sp in ("cat", "dog") if sp in current for row in current[sp][2]]
        if not subjects:
            ui.live_dock_message("等待已录入物种出现", icon_name="paw", icon_color=ui.muted)
            return
        # Slow results are labelled with age, never projected onto a different live scene.
        ui.panel(10, 396, 486, 74, ui.bg, r=22, border=ui.line, glass=True)
        for i, (sp, track, name, box, thumb, detail) in enumerate(subjects[:4]):
            age = now - current[sp][0]
            lbl = ("猫" if sp == "cat" else "狗") + (str(track) if not name else "")
            accent = ui.amber if sp == "cat" else ui.water
            if len(subjects) == 1:
                x, y = 20, 405
            else:
                x, y = 18 + (i % 2) * 238, 401 + (i // 2) * 34
            if thumb and len(subjects) <= 2:
                icon = ui.image.from_bytes(36, 36, ui.image.Format.FMT_RGB888, thumb)
                ui.canvas.draw_image(x, y + (8 if len(subjects) == 1 else 14), icon)
                tx = x + 44
            else:
                tx = x + 4
            reason, score, threshold, branch, light, suggestion, source = detail
            if not self.show_hints or name:
                suggestion = None
            if suggestion:
                caption = ("疑似 " + suggestion) if len(subjects) > 1 else (lbl + "  疑似 " + suggestion)
                ui.text(tx, y, caption, ui.amber, size="sm" if len(subjects) > 1 else "md")
            else:
                title = identity_title(name, source)
                if title == name:
                    title = lbl + "  " + (name or "未确认")
                ui.text(tx, y, title[:12], accent if name else ui.muted, size="sm" if len(subjects) > 1 else "md")
            if len(subjects) == 1:
                if name:
                    active = self.observer.tracks and any(
                        spot.trail.species == sp and spot.trail.label == name
                        for spot in self.observer.tracks.live(now)
                    )
                    state = ("跟踪" if age >= 1 or source == "track" else "确认") if active else "上条"
                    ui.text(366, 406, state + " " + age_label(age), ui.mint if active else ui.muted, size="sm")
                evidence = {"dual": "脸身", "face_only": "仅脸", "body_only": "仅身"}.get(branch, "")
                tips = {
                    "warming_up": "请保持画面稳定",
                    "below_threshold": "相似度不足",
                    "coat_color_mismatch": "毛色不符",
                    "ambiguous_match": "多个档案相近",
                    "identity_conflict": "身份冲突",
                    "no_gallery": "尚无身份档案",
                    "no_night_gallery": "请补录夜视档案",
                    "insufficient_support": "脸和身体证据不足",
                }
                lighting = {"day": "日间 ", "night": "夜视 "}.get(light, "")
                line = f"{lighting}{evidence} 相似 {score:.2f} / {threshold:.2f}"
                if source == "track":
                    line = f"{lighting}身体与位置连续 · 跟踪中"
                elif reason in ("no_night_gallery", "no_gallery"):
                    line = f"{lighting}当前光照无可比对样本"
                ui.text(tx, 440, line, ui.muted, size="sm")
                if not name and not suggestion:
                    hint = tips.get(reason, "等待更多画面")
                    if reason == "below_threshold" and (
                        box[0] <= 1 or box[1] <= 1 or box[2] >= 639 or box[3] >= 479
                    ):
                        hint = "请后退拍全身体"
                    ui.text(318, 406, hint, ui.water, size="sm")
        ages = [
            f"{lbl} {age_label(now - current[sp][0])}"
            for sp, lbl in (("cat", "猫"), ("dog", "狗"))
            if sp in current
            and current[sp][2]
            and now - current[sp][0] >= 1
            and (len(subjects) > 1 or not subjects[0][2])
        ]
        if ages:
            ui.panel(410, 60, 220, 36, ui.bg, r=18, border=ui.line, glass=True)
            ui.text(424, 69, "  ".join(ages), ui.water, size="sm")

    def resolved_card(self, card):
        if not card.get("pending") or not self.observer:
            return card
        results = self.observer.resolved
        stamp = card["stamp"]
        if stamp not in results and (not results or stamp > max(results)):
            return card
        return next(
            (
                c
                for c in results.get(stamp, ())
                if c["position"] == card["position"] and c["species"] == card["species"]
            ),
            dict(card, pending=False, following=None, reason="skipped"),
        )

    def card_title(self, card):
        animal = ("猫" if card["species"] == "cat" else "狗") + str(card["track"])
        if not self.link_identity:
            return animal
        if card.get("following"):
            return "跟踪 " + card["following"]
        if card.get("pending"):
            return "身份识别中"
        if card["name"]:
            return identity_title(card["name"], card.get("identity_evidence"))
        if self.show_hints and card["hint"]:
            return "疑似 " + card["hint"]
        return animal + " · " + identity_reason(card.get("reason"))

    def cards(self, ui):
        now = time.monotonic()
        ui.checkbox(self.link_identity, "猫狗身份识别", "link_identity", 464, 60, 166, h=40, glass=True)
        if not self.active:
            if self.link_identity and self.profiles.offline:
                ui.button(336, 60, 120, 40, "本机识别", "use_local", r=20, glass=True, size="sm")
            ui.live_dock_message(
                self.note or ("准备关联本机档案与行为" if self.link_identity else "准备逐只分析行为和情绪"),
                icon_name="paw",
                icon_color=ui.amber,
            )
            return
        self.live_boxes(ui, now, 58)
        if self.link_identity:
            ui.button(336, 60, 120, 40, "识别详情", "decisions", 0, r=20, glass=True, size="sm")
        epoch, cards = self.observer.display(now)
        if not cards:
            ui.live_dock_message(self.observer.status, icon_name="paw", icon_color=ui.amber)
            return
        page = self.card_page if len(cards) > 2 else 0
        if len(cards) > 2:
            ui.button(516, 352, 114, 40, f"换页 {page + 1}/2", "card_page", r=20, glass=True, size="sm")
        visible = cards[page * 2 : page * 2 + 2]
        width = 486 if len(visible) == 1 else 238
        for i, card in enumerate(visible):
            card = self.resolved_card(card)
            tracks = self.observer.tracks
            history = epoch != self.observer.epoch or (tracks and not tracks.active(card, now))
            x = 10 + i * 248
            sp = card["species"]
            sp_accent = ui.amber if sp == "cat" else ui.water
            name = card["name"] or card.get("following")
            if history:
                state, color = "上条", ui.muted
            elif card.get("following") or card.get("identity_evidence") == "track":
                state, color = "跟踪", ui.water
            elif name:
                state, color = "确认", sp_accent
            elif self.show_hints and card["hint"]:
                state, color = "疑似", ui.amber
            else:
                state, color = "", ui.muted
            title = (name or self.card_title(card))[:8]
            if state == "疑似":
                title = card["hint"][:8]
            ui.panel(x, 402, width, 68, ui.bg, r=34, border=color, glass=True)
            if card["thumb"]:
                icon = ui.image.from_bytes(36, 36, ui.image.Format.FMT_RGB888, card["thumb"])
                ui.canvas.draw_image(x + 14, 418, icon)
            else:
                ui.icon(sp if sp in ("cat", "dog") else "paw", x + 16, 422, size=26, color=sp_accent, bg=None if ui._rgba_ok else ui.bg)
            ui.text(x + 56, 410, title, ui.white, size="md" if width == 486 else "sm")
            behavior = "理毛" if width == 238 and card["behavior"] == "梳理毛发" else card["behavior"]
            ui.text(x + 56, 440, behavior + " · " + card["emotion"], color, size="sm")
            mood_key, mood_col = ui.mood_for(card["emotion"])
            if mood_key:
                ui.icon(
                    "mood_" + mood_key,
                    x + width - 46,
                    419,
                    size=32,
                    color=mood_col,
                    bg=None if ui._rgba_ok else ui.bg,
                    species=sp if sp in ("cat", "dog") else "cat",
                )
            if width == 486:
                if state:
                    ui.panel(x + width - 118, 410, 56, 26, ui.card, r=13)
                    ui.text(x + width - 108, 414, state, color, size="sm")
                ui.text(x + width - 122, 441, age_label(now - card["stamp"]), ui.muted, size="sm")
            ui.buttons.append((x, 402, width, 68, "card", (card,)))

    @staticmethod
    def evidence(ui, top, text):
        clean = " ".join(text.split())
        for i in range(0, min(len(clean), 50), 25):
            ui.text(32, top + 28 * (i // 25), clean[i : i + 25], ui.white)

    def detail(self, ui):
        card = self.selected_card
        if not card:
            ui.page = "home"
            return
        card = self.resolved_card(card)
        self.selected_card = card
        ui.text(112, 18, self.card_title(card)[:10], ui.white)
        ui.button(410, 10, 122, 42, "停止观察", "end", r=21, danger=True, icon="stop", size="sm")
        seconds = max(0, int(time.monotonic() - card["stamp"]))
        ui.text(20, 76, card["behavior"], ui.amber)
        ui.text(138, 80, f"采样于 {seconds} 秒前", ui.muted, size="sm")
        mood_key, mood_col = ui.mood_for(card["emotion"])
        if mood_key:
            ui.panel(476, 72, 148, 42, ui.card, r=21, border=ui.line)
            ui.icon("mood_" + mood_key, 486, 78, size=30, color=mood_col, bg=ui.card, species=card.get("species", "cat"))
            ui.text(526, 84, card["emotion"], mood_col, size="sm")
        ui.panel(16, 124, 608, 254, ui.card, r=18, border=ui.line)
        ui.text(32, 138, "行为依据", ui.amber, size="sm")
        self.evidence(ui, 166, card["evidence"] or "暂无线索")
        ui.canvas.draw_line(32, 240, 608, 240, ui.line, thickness=1)
        ui.text(32, 254, "情绪推测 · " + card["detail"], ui.mint, size="sm")
        self.evidence(ui, 282, card["mood_evidence"] or "暂无线索")
        ui.panel(16, 394, 608, 66, ui.card, r=18, border=ui.line)
        if card.get("following"):
            text = "按连续轨迹显示，本帧未关联档案"
        elif card.get("pending"):
            text = "正在识别身份，尚未关联档案"
        elif self.link_identity and not card["name"]:
            text = identity_reason(card.get("reason"))
            if card.get("score") is not None:
                text += f"  相似度 {card['score']:.3f} / {card['threshold']:.3f}"
        elif card["status"] == "candidate":
            text = "正在等待连续行为证据"
        else:
            state = "持续中" if card["status"] == "active" else "待确认"
            text = f"{card['event']}   {card['duration']:.1f} 秒   {state}"
        ui.text(30, 417, text, ui.amber, size="sm")

    def decisions(self, ui):
        ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
        ui.text(138, 18, "本机身份结果", ui.white)
        ui.button(410, 10, 122, 42, "停止观察", "end", r=21, danger=True, icon="stop", size="sm")
        checks = self.observer.checks if self.observer else ()
        if not checks:
            ui.panel(20, 116, 600, 148, ui.card, r=20, border=ui.line)
            ui.text(42, 152, "等待本机完成第一次身份识别", ui.white)
            ui.text(42, 200, "请让猫狗的脸和身体同时入镜", ui.amber, size="sm")
            return
        page = min(self.decision_page, (len(checks) - 1) // 3)
        for i, check in enumerate(checks[page * 3 : page * 3 + 3]):
            y = 76 + 108 * i
            age = max(0, int(time.monotonic() - check["stamp"]))
            accent = ui.amber if check["species"] == "cat" else ui.water
            ui.panel(14, y, 612, 98, ui.card, r=18, border=accent if check["name"] else ui.line)
            if check["thumb"]:
                icon = ui.image.from_bytes(36, 36, ui.image.Format.FMT_RGB888, check["thumb"])
                ui.canvas.draw_image(26, y + 10, icon)
            hint = check["hint"] if self.show_hints else None
            name = identity_title(check["name"], check.get("identity_evidence"))
            title = name or ("疑似 " + hint if hint else identity_reason(check["reason"]))
            ui.text(74, y + 12, title, accent if name else ui.water)
            ui.text(508, y + 14, f"{age} 秒前", ui.muted, size="sm")
            if "score" not in check:
                ui.text(
                    74,
                    y + 52,
                    "请让脸和身体同时入镜"
                    if check["reason"] == "no_detection"
                    else "请录入对应物种的本机档案",
                    ui.muted,
                    size="sm",
                )
                continue
            branch = {"face_only": "仅脸部", "body_only": "仅身体", "dual": "脸和身体"}.get(
                check["branch"], ""
            )
            if check.get("identity_evidence") == "track":
                line = "身体与位置连续 · 跟踪最多 3 秒"
            elif check["reason"] in ("no_gallery", "no_night_gallery"):
                line = "当前光照下无可比对样本"
            else:
                line = f"{branch} · 相似 {check['score']:.3f} / 确认线 {check['threshold']:.3f}"
            ui.text(74, y + 46, line, ui.white, size="sm")
            message = "已关联同帧行为" if check["linked"] else "尚未关联行为"
            light = "夜视" if check["light"] == "night" else "日间"
            ui.text(74, y + 72, f"{light} · {check['count']} 帧 · {message}", ui.muted, size="sm")
        if page:
            ui.button(14, 412, 136, 50, "上一页", "decisions", page - 1, r=20, size="sm")
        ui.text(288, 426, f"{page + 1} / {(len(checks) + 2) // 3}", ui.amber, size="sm")
        if 3 * (page + 1) < len(checks):
            ui.button(490, 412, 136, 50, "下一页", "decisions", page + 1, r=20, size="sm")

    def digest(self, ui):
        ui.text(116, 18, "今日吃喝", ui.white)
        for i, (label, question) in enumerate((("drinking", "谁喝过水？"), ("eating", "谁吃过饭？"))):
            ui.button(14 + 310 * i, 78, 300, 60, question, "digest", label, 0, r=18,
                      primary=self.digest_label == label)
        totals = []
        for pet in self.profiles.rows:
            if pet.get("local"):
                rows = [r for r in self.records.completed_today(pet["id"]) if r["behavior"] == self.digest_label]
                totals.append((pet, rows))
        totals.sort(key=lambda entry: -entry[1][0]["start"] if entry[1] else 0)
        page = self.digest_page
        for i, (pet, rows) in enumerate(totals[page * 3:page * 3 + 3]):
            y = 154 + i * 84
            if rows:
                ui.button(14, y, 612, 74, "", "digest_pet", pet, r=16)
                recent = wall_time(rows[0]["start"]).strftime("%H:%M")
                seconds = sum(r["duration"] for r in rows)
                ui.text(284, y + 16, f"{len(rows)} 次    共 {seconds:.1f} 秒", ui.water, size="sm")
                ui.text(284, y + 42, f"最近 {recent}   查看依据", ui.mint, size="sm")
            else:
                ui.panel(14, y, 612, 74, ui.card, r=16, border=ui.line)
                ui.text(284, y + 28, "暂无已确认记录", ui.muted, size="sm")
            ui.icon(pet["species"], 30, y + 24, size=26, color=ui.amber, bg=ui.card)
            ui.text(72, y + 24, display_name(pet), ui.white)
        if page:
            ui.button(14, 414, 136, 48, "上一页", "digest", self.digest_label, page - 1, size="sm")
        ui.text(214, 428, "仅统计已完成的事件", ui.muted, size="sm")
        if (page + 1) * 3 < len(totals):
            ui.button(490, 414, 136, 48, "下一页", "digest", self.digest_label, page + 1, size="sm")

    def recent(self, ui):
        observation_runtime(self.folder)
        from petbot_edge.runners.gemini_live import BEHAVIOR_LABELS

        row = self.profiles.selected
        items = self.records.items(row["id"])
        if self.recent_label:
            items = [r for r in self.records.completed_today(row["id"]) if r["behavior"] == self.recent_label]
        drinks, meals = self.records.today(row["id"])
        ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
        ui.text(138, 18, display_name(row) + " · 事件回看", ui.white)
        ui.text(22, 78, f"今日已完成    饮水 {drinks} 次    进食 {meals} 次", ui.water, size="sm")
        page = min(self.record_page, max(0, (len(items) - 1) // 3))
        for i, item in enumerate(items[page * 3 : page * 3 + 3]):
            y = 112 + i * 98
            ui.button(14, y, 612, 88, "", "evidence", item, r=18)
            state = {"completed": "已结束", "interrupted": "中断", "active": "持续中"}.get(
                item["status"], "待确认")
            stamp = wall_time(item["start"]).strftime("%m-%d %H:%M")
            label = BEHAVIOR_LABELS.get(item["behavior"], "未知")
            ui.text(28, y + 12, f"{stamp}   {label}   {item['duration']:.1f} 秒", ui.amber, size="sm")
            ui.text(494, y + 12, state, ui.mint if state == "已结束" else ui.muted, size="sm")
            ui.text(28, y + 48, item["evidence"][:30], ui.white, size="sm")
        if self.records.error:
            ui.text(184, 428, "存储异常，部分记录仅本次可见", ui.coral, size="sm")
        else:
            ui.text(288, 428, f"{page + 1} / {max(1, (len(items) + 2) // 3)}", ui.muted, size="sm")
        if page:
            ui.button(14, 412, 140, 50, "上一页", "recent", page - 1, r=20, size="sm")
        if (page + 1) * 3 < len(items):
            ui.button(486, 412, 140, 50, "下一页", "recent", page + 1, r=20, size="sm")

    def event_detail(self, ui):
        from petbot_edge.runners.gemini_live import BEHAVIOR_LABELS

        item = self.review_item
        title = display_name(self.profiles.selected) + " · " + BEHAVIOR_LABELS.get(item["behavior"], "未知")
        ui.text(116, 18, title, ui.white)
        stamp = wall_time(item["start"]).strftime("%m-%d %H:%M:%S")
        ui.text(20, 82, f"{stamp}   {item['zone']}   {item['duration']:.1f} 秒", ui.water)
        for i, photo in enumerate(self.review_images):
            x = 14 + i * 206
            ui.panel(x, 126, 198, 150, ui.card, r=14, border=ui.line)
            if photo:
                ui.canvas.draw_image(x + 99 - photo.width() // 2, 201 - photo.height() // 2, photo)
        y = 298 if self.review_images else 152
        label = "连续确认片段" if item.get("partial") else "观察依据"
        ui.text(20, y, f"{label} · {item['count']} 次采样", ui.amber)
        for i in range(3):
            ui.text(20, y + 40 + i * 26, item["evidence"][i * 32:(i + 1) * 32], ui.white, size="sm")
        outcome = "已完成" if item["status"] == "completed" else "未计入完成次数"
        saved = "本机已保存" if item.get("saved") else "仅本次可见"
        ui.text(20, 440, outcome + " · " + saved, ui.muted, size="sm")
