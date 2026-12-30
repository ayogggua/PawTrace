# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-623cb79228eaffd4
"""On-device pet profiles with independent offline and Mac identity enrollment."""

import json
import os
import re
import secrets
import tempfile
import threading
import time
from contextlib import suppress
from pathlib import Path

import edge
from enrollment import FAST_SECONDS


def status_label(row):
    if row.get("local"):
        if row["species"] == "cat":
            return "本机 V2 + Mac" if "mac_id" in row else "本机 V2"
        return "本机和 Mac" if "mac_id" in row else "本机已录入"
    if row.get("legacy"):
        return "待建 V2 档"
    return "Mac 已录入" if "mac_id" in row else "待录入身份"


SPECIES = {"cat": "猫", "dog": "狗"}
PRESETS = ("团子", "奶茶", "豆豆", "布丁", "小白", "可乐", "花花", "球球")
KEYS = (
    "小大花黑白虎灰橘金米多可乐豆奶糖布丁圆球宝贝旺福咪喵汪毛栗果茶雪云星桃",
    "一二三四五六七八九十大小阿橙胖乖仔团糯点灰黄斑皮银杏瓜仔喵毛猫狗来喜安平",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    "abcdefghijklmnopqrstuvwxyz0123456789",
)
OUTCOME = {
    "created": "身份已录入 Mac",
    "insufficient": "特征不足，请靠近再录一次",
    "duplicate": "Mac 有同名档案，请核对",
    "review": "与已有身份相似，未合并",
    "ambiguous": "请只拍一只宠物，重新录入",
    "failed": "录入失败，请重试",
}


def display_name(row):
    return row.get("alias", row["name"])


def sample_label(report):
    return f"脸部 {report.get('face', 0)} 份    身体 {report.get('bodies', 0)} 份"


def advice(report, species):
    if not report:
        return "请拍清正脸和完整身体"
    if species == "cat" and not report.get("face"):
        return "缺少清晰正脸，建议补录"
    if not report.get("bodies"):
        return "缺少完整身体，建议后退补录"
    if species == "cat" and report.get("added_face") == 0:
        return "这次只新增了身体样本，请换角度拍清猫脸"
    if species == "cat" and report.get("added_bodies") == 0:
        return "这次只新增了脸部样本，请后退拍到全身"
    if report.get("v2") and report.get("bodies") == 1:
        return "仅一份身体样本，建议补拍完整侧身"
    if report.get("v2") and report.get("face") == 1:
        return "仅一份脸部样本，建议补拍正脸和侧脸"
    if report.get("low_change"):
        return "画面变化少，建议换角度补录"
    if report.get("similar_faces"):
        return "脸部样本相近，建议补拍侧脸"
    return "换角度可补充不同样本"


def rejection(report):
    if report.get("rejection") == "cat_quality":
        return "请拍清猫脸或完整身体，保持镜头稳定"
    if report.get("rejection") == "window":
        return "画面过暗或黑边过大，请补光并调整构图"
    qc = report.get("qc", {})
    cause = max(qc, key=qc.get, default=None)
    if cause and qc[cause]:
        return {
            "too_small": "目标太小，请让宠物靠近",
            "blurry": "画面模糊，请稳住镜头并补光",
            "truncated": "画面截断，请后退露出全身",
            "outro_dark": "画面过暗，请增加光照",
        }[cause]
    if not report.get("valid"):
        return "未获得有效画面，请检查物种和构图"
    return "有效画面或样本不足，请换角度重录"


def load_portrait(path, width=143, height=132):
    import cv2
    from maix import image

    if isinstance(path, (bytes, bytearray)):
        import numpy as np
        img = cv2.imdecode(np.frombuffer(path, np.uint8), cv2.IMREAD_COLOR)
    elif not path or path.is_symlink() or not path.is_file():
        return None
    else:
        img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    r = min(width / w, height / h)
    w, h = max(1, round(w * r)), max(1, round(h * r))
    rgb = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return image.from_bytes(w, h, image.Format.FMT_RGB888, rgb.tobytes())


class Profiles:
    def __init__(self, folder):
        self.path = folder / "profiles.json"
        self.offline = edge.available(folder)
        self.local = False
        self.light = "auto"
        self.source = "video"
        self.assistant = None
        self.phase = ""
        self.vertical = False
        self.stills = []
        self.still = None
        self.capture_seconds = 10
        self.point = None
        self.replacing = self.editing = self.applying = False
        self.report = {}
        self.pending = self.preview = self.portrait = self.client = None
        self.progress = 0
        self.cancelled = threading.Event()
        self.worker = None
        self.rows = []
        self.valid = True
        self.offset = 0
        self.message = ""
        self.selected = None
        self.buffer = None
        self.result = None
        try:
            if self.path.is_symlink():
                raise ValueError
            if self.path.exists():
                self.rows = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(self.rows, list) or any(
                    not (
                        r["species"] in SPECIES
                        and re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,8}", r["name"])
                        and re.fullmatch("[0-9a-f]{24}", r["id"])
                        and (
                            "alias" not in r
                            or re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,8}", r["alias"])
                        )
                        and ("mac_id" not in r or re.fullmatch("[0-9a-f]{24}", r["mac_id"]))
                    )
                    for r in self.rows
                ):
                    raise ValueError
                for row in self.rows:
                    row["local"] = edge.belongs_to_profile(folder, row)
                    row["legacy"] = edge.legacy_archive(folder, row) is not None
        except (OSError, TypeError, ValueError, KeyError):
            self.valid = False
            self.rows = []
            self.message = "档案无法读取，已保留原文件"

    def write(self, rows):
        if not self.valid:
            return False
        tmp = self.path.with_suffix(".tmp")
        try:
            if tmp.is_symlink():
                raise OSError
            with tmp.open("w", encoding="utf-8") as out:
                os.fchmod(out.fileno(), 0o600)
                json.dump(rows, out, ensure_ascii=False)
                out.flush()
                os.fsync(out.fileno())
            tmp.replace(self.path)
            self.rows = rows
            return True
        except OSError:
            self.message = "未能保存，请检查存储"
            return False

    def _set(self, row):
        if self.write([row if old["id"] == row["id"] else old for old in self.rows]):
            self.selected = row
            return True
        return False

    def commit(self, ui):
        if not self.name:
            self.message = "请先输入昵称"
            return
        for row in self.rows:
            if self.editing and row["id"] == self.selected["id"]:
                continue
            if self.name.casefold() in (row["name"].casefold(), display_name(row).casefold()):
                self.message = "昵称已存在"
                return
        if self.editing:
            row = dict(self.selected)
            if row.get("mac_id") or row.get("local") or row.get("legacy"):
                row["alias"] = self.name
            else:
                row.update(name=self.name, species=self.species)
                row.pop("alias", None)
            if not self._set(row):
                return
        else:
            row = dict(id=secrets.token_hex(12), name=self.name, species=self.species)
            if not self.write([row, *self.rows]):
                return
            self.offset = 0
        self.open_profile(ui, row)

    def open_profile(self, ui, row, message=""):
        self.selected = row
        self.message = message
        self.report = {}
        self.portrait = None
        self.editing = False
        ui.page = "profile"
        if row.get("local"):
            try:
                from enrollment import archive_summary

                if not edge.belongs_to_profile(self.path.parent, row):
                    raise ValueError
                archive = edge.archive_path(self.path.parent, row)
                self.report = archive_summary(archive)
                self.portrait = load_portrait(archive / "thumbnail.jpg")
            except (ValueError, OSError, TypeError, KeyError):
                self.message = "身份样本无法读取，请重新建档"
        elif row.get("legacy"):
            archive = edge.legacy_archive(self.path.parent, row)
            if archive:
                with suppress(ValueError, OSError):
                    self.portrait = load_portrait(archive / "thumbnail.jpg")

    def manage_mac(self, ui, pet):
        alias = pet.get("pet_id")
        if not self.valid or not re.fullmatch(r"[0-9a-f]{24}", str(alias)):
            return
        for row in self.rows:
            if row.get("mac_id") == alias:
                self.open_profile(ui, row)
                return
        name, sp = pet["name"], pet["species"]
        if sp not in SPECIES or not re.fullmatch(r"[a-zA-Z0-9\u4e00-\u9fff]{1,8}", name):
            self.message = "此 Mac 档案暂不支持导入"
            ui.page = "profiles"
            return
        self.linking = dict(mac_id=alias, name=name, species=sp)
        self.conflict = next(
            (
                r
                for r in self.rows
                if name.casefold() in (r["name"].casefold(), display_name(r).casefold())
            ),
            None,
        )
        ui.page = "link_profile"

    def remove(self, ui):
        row = self.selected
        if not edge.LOCK.acquire(blocking=False):
            self.message = "识别正在退出，请稍后重试"
            ui.page = "profile"
            return
        try:
            if self.clear_only:
                rows = [
                    dict(x, local=False, legacy=False) if x["id"] == row["id"] else x for x in self.rows
                ]
            else:
                rows = [x for x in self.rows if x["id"] != row["id"]]
            locations = []
            if row.get("local"):
                if not edge.belongs_to_profile(self.path.parent, row):
                    raise ValueError
                locations.append(edge.archive_path(self.path.parent, row))
            legacy = edge.legacy_archive(self.path.parent, row)
            if legacy:
                locations.append(legacy)
            if locations:
                with tempfile.TemporaryDirectory(dir=self.path.parent / "private") as tmp:
                    parked = []
                    try:
                        for i, location in enumerate(locations):
                            backup = Path(tmp) / str(i)
                            location.rename(backup)
                            parked.append((backup, location))
                        if not self.write(rows):
                            raise ValueError
                    except Exception:
                        for backup, location in reversed(parked):
                            backup.rename(location)
                        raise
            elif not self.write(rows):
                raise ValueError
            try:
                ui.modes.records.forget(row["id"])
            except OSError:
                ui.modes.records.error = True
                self.selected = None
                ui.page = "profiles"
                self.message = "身份已清除，部分本机事件清除失败"
                return
            if self.clear_only:
                self.open_profile(
                    ui, next(x for x in self.rows if x["id"] == row["id"]), "本机身份已清除"
                )
            else:
                self.portrait = None
                self.selected = None
                self.offset = 0
                self.message = ""
                ui.page = "profiles"
        except (ValueError, OSError):
            self.message = "移除失败，请检查档案"
            ui.page = "profile"
        finally:
            edge.LOCK.release()

    def discard(self):
        pending, self.pending = self.pending, None
        self.preview = None
        if pending and pending.get("proposal"):
            pending["proposal"].discard()
        if pending and pending.get("ticket"):
            client = self.client

            def cancel():
                with suppress(Exception):
                    client.enrollment(pending["ticket"], "cancel")

            threading.Thread(target=cancel, daemon=True).start()

    def confirm(self, ui, merge, *, distinct=False):
        if not self.pending or ui.page != ("distinct" if distinct else "review_profile"):
            return
        if self.pending.get("similar") and not distinct:
            ui.page = "distinct"
            return
        pending, self.pending = self.pending, None
        self.preview = None
        self.cancelled.clear()
        self.applying = True
        ui.page = "saving"

        def save():
            proposal = pending.get("proposal")
            try:
                if self.local:
                    if merge:
                        outcome = edge.supplement(self.path.parent, self.selected, proposal)
                    else:
                        with edge.LOCK:
                            outcome = proposal.confirm(distinct=distinct)
                else:
                    outcome = self.client.enrollment(pending["ticket"], "confirm")
            except Exception as exc:
                print("Profile commit", type(exc).__name__, flush=True)
                outcome = {"status": "failed" if self.local else "network"}
            finally:
                if proposal:
                    proposal.discard()
            self.result = outcome

        self.worker = threading.Thread(target=save, name="profile-commit", daemon=True)
        self.worker.start()

    def handle(self, ui, action, args):
        if ui.page == "saving":
            if action == "cancel_enroll" and self.local and not self.applying:
                self.cancelled.set()
            return True
        if action in ("back", "home", "exit", "cancel_capture"):
            self.buffer = None
            self.stills, self.still = [], None
            if ui.page == "distinct" and action == "back":
                ui.page = "review_profile"
                return True
            if ui.page in ("review_profile", "distinct"):
                self.discard()
            if action in ("home", "exit"):
                return False
            if ui.page in (
                "profile",
                "create",
                "keys",
                "capture",
                "photo_capture",
                "capturing",
                "remove",
                "pets",
                "manage",
                "review_profile",
                "quality",
                "link_profile",
                "rejected",
                "rescue",
                "assist_consent",
                "clear_history",
            ):
                if self.valid:
                    self.message = ""
                old_page = ui.page
                ui.page = {
                    "keys": "create",
                    "create": "profile" if self.editing else "profiles",
                    "link_profile": "pets",
                    "capture": "profile",
                    "photo_capture": "capture",
                    "capturing": "profile",
                    "manage": "profile",
                    "quality": "profile",
                    "rejected": "profile",
                    "rescue": "profile",
                    "assist_consent": "capture",
                    "clear_history": "manage",
                    "review_profile": "profile",
                    "remove": "manage",
                }.get(old_page, "profiles")
                return True
            return False
        if action == "profiles":
            if ui.modes.mode in ("edge", "remote") or ui.modes.pet_mode:
                ui.modes.stop()
            ui.page = "profiles"
            if self.valid:
                self.message = ""
        elif action == "profiles_page":
            self.offset = args[0]
        elif action == "mac_profile":
            self.manage_mac(ui, args[0])
        elif action == "link_confirm" and ui.page == "link_profile":
            if self.conflict:
                if self.conflict.get("mac_id") or any(
                    self.linking[k] != self.conflict[k] for k in ("species", "name")
                ):
                    return True
                item = dict(self.conflict, **self.linking)
                ok = self._set(item)
            else:
                item = dict(id=secrets.token_hex(12), **self.linking)
                ok = self.write([item, *self.rows])
            if ok:
                self.open_profile(ui, item)
        elif action in ("create", "edit_profile") and self.valid:
            self.editing = action == "edit_profile"
            self.species = self.selected["species"] if self.editing else "cat"
            self.name = display_name(self.selected) if self.editing else ""
            self.message = ""
            ui.page = "create"
        elif action == "species":
            if not self.editing or not (
                self.selected.get("local") or self.selected.get("mac_id") or self.selected.get("legacy")
            ):
                self.species = args[0]
        elif action == "preset":
            self.name = args[0]
            self.message = ""
        elif action == "keys":
            self.keyboard = args[0]
            ui.page = "keys"
        elif action == "char":
            self.name = (self.name + args[0])[:8]
        elif action == "erase":
            self.name = self.name[:-1]
        elif action == "done":
            self.message = ""
            ui.page = "create"
        elif action == "store_profile":
            self.commit(ui)
        elif action == "profile":
            self.open_profile(ui, args[0])
        elif action in ("manage", "quality"):
            self.message = ""
            ui.page = action
        elif action == "remove":
            self.clear_only = args[0]
            ui.page = "remove"
        elif action == "clear_history" and ui.page == "manage":
            ui.page = "clear_history"
        elif action == "clear_now" and ui.page == "clear_history":
            if not edge.LOCK.acquire(blocking=False):
                self.open_profile(ui, self.selected, "观察正在退出，请稍后重试")
                return True
            try:
                ui.modes.records.forget(self.selected["id"])
                message = "本机事件与关键帧已清除"
            except OSError:
                message = "清除失败，请检查本机存储"
            finally:
                edge.LOCK.release()
            self.open_profile(ui, self.selected, message)
        elif action == "delete_profile" and ui.page == "remove":
            self.remove(ui)
        elif action == "use_local":
            if ui.modes.select(ui, "edge"):
                ui.modes.use_identity = True
                ui.modes.all_objects = False
                ui.modes.save()
                ui.page = "home"
            else:
                self.message = ui.modes.note
        elif action == "save_candidate":
            self.confirm(ui, args[0])
        elif action == "distinct" and ui.page == "distinct":
            self.confirm(ui, False, distinct=True)
        elif action == "discard_candidate":
            self.discard()
            self.message = "已放弃本次采集"
            ui.page = "profile"
        elif action == "light" and ui.page == "capture":
            self.light = args[0]
        elif action == "helper" and ui.page == "capture" and self.local:
            self.assistant = args[0]
        elif action == "vertical" and ui.page == "capture" and self.local and self.selected["species"] == "dog":
            self.vertical = not self.vertical
        elif action == "choose_still" and ui.page == "rescue" and self.stills:
            self.index = (self.index + args[0]) % len(self.stills)
            self.still = load_portrait(self.stills[self.index], 356, 267)
        elif action == "use_still" and ui.page == "rescue" and self.stills:
            jpg = self.stills[self.index]
            self.stills, self.still = [], None
            self.source, self.assistant, self.point = "photo", None, None
            meta = {k: self.selected[k] for k in ("name", "species")}
            self.buffer = bytearray(json.dumps(meta, ensure_ascii=False).encode() + b"\n")
            self.submit(ui, jpg)
        elif action == "take_photo" and ui.page == "capture":
            ui.page = "photo_capture"
        elif action in ("capture", "capture_local", "record_profile", "snap", "target_photo", "assist_ok"):
            if action in ("capture", "capture_local"):
                self.local = action == "capture_local"
                self.replacing = bool(self.selected.get("local" if self.local else "mac_id"))
                self.light = "auto"
                self.assistant = self.mac_helper = None
                self.vertical = False
                self.stills, self.still = [], None
                if self.local and self.selected["species"] == "cat":
                    from client import DeviceClient
                    with suppress(ValueError, KeyError, TypeError, OSError, AttributeError):
                        self.mac_helper = DeviceClient.mac(self.path.parent)
            if self.local and not self.offline:
                self.message = "本机身份组件未安装"
            elif not self.local and (
                not ui.link
                or not getattr(ui.link.client, "paired", False)
                or ui.modes.mode != "mac"
                or not ui.link.connected
            ):
                self.message = "请在推理设置连接 Mac 本地模型"
            elif (
                ui.link and (ui.link.busy or ui.link.client.session or ui.link.lease)
            ) or ui.modes.active:
                self.message = "请先停止观察"
            elif action in ("capture", "capture_local"):
                self.message = ""
                ui.page = "capture"
            elif action == "record_profile" and self.assistant:
                ui.page = "assist_consent"
            elif ui.page in ("capture", "photo_capture") or (
                ui.page == "assist_consent" and action == "assist_ok" and self.assistant
            ):
                self.source = "video" if action in ("record_profile", "assist_ok") else "photo"
                self.capture_seconds = (
                    FAST_SECONDS
                    if self.local and self.selected["species"] == "cat" and not ui.modes.align_faces
                    else 10
                )
                self.point = args if action == "target_photo" else None
                meta = {k: self.selected[k] for k in ("name", "species")}
                self.buffer = bytearray(json.dumps(meta, ensure_ascii=False).encode() + b"\n")
                self.count = 0
                self.start = self.next_at = time.monotonic()
                ui.page = "capturing"
            if self.message:
                ui.page = "profile"
        else:
            return False
        return True

    def step(self, ui, frame):
        if self.result is not None:
            result, self.result = self.result, None
            status = result["status"]
            if self.cancelled.is_set() and not self.applying and self.local and status != "ready":
                status = "cancelled"
            if status in ("ambiguous", "insufficient") and result.get("stills"):
                self.stills, self.index = result["stills"], len(result["stills"]) - 1
                self.still = load_portrait(self.stills[self.index], 356, 267)
                ui.page = "rescue"
                return
            if status == "ready":
                self.pending = result
                if self.cancelled.is_set():
                    self.discard()
                    status = "cancelled"
                else:
                    if self.local:
                        try:
                            self.preview = load_portrait(result.get("preview") or
                                                         result["proposal"].path / "thumbnail.jpg")
                        except (ValueError, OSError):
                            self.preview = None
                    ui.page = "review_profile"
                    return
            msg = OUTCOME.get(status, "连接失败，请在 Mac 档案中核对")
            if status == "created":
                if self.local:
                    item = dict(self.selected, local=True)
                    quality = result.get("quality", {})
                    msg = (
                        f"新增脸部 {quality['added_face']} 份 · 身体 {quality['added_bodies']} 份"
                        if item["species"] == "cat" and "added_face" in quality and "added_bodies" in quality
                        else "已更新本机身份"
                        if self.replacing
                        else "已在本机保存身份"
                    )
                    if not self._set(item):
                        self.selected = item
                        msg = "已保存身份，重新打开可恢复关联"
                elif re.fullmatch("[a-f0-9]{24}", result.get("pet_id", "")):
                    if not self._set(dict(self.selected, mac_id=result["pet_id"])):
                        msg = "已录入 Mac，本机未保存关联"
            elif status == "duplicate" and self.local:
                msg = "本机身份已变化，未覆盖"
            elif status == "ambiguous" and result.get("quality", {}).get("v2"):
                msg = (
                    "未定位到唯一目标，请靠近并点选猫脸"
                    if self.source == "photo"
                    else "有多只猫或轨迹中断，请单独拍摄"
                )
            elif status == "unchanged":
                msg = "样本重复或已满，原档案未改动"
            elif status == "cancelled":
                msg = "已取消录入"
            elif status == "insufficient":
                self.rejected = result.get("quality", {})
                ui.page = "rejected"
                return
            elif status == "review" and self.local and self.replacing:
                msg = "新样本与其他档案相似，原档案未改动"
            self.open_profile(ui, self.selected, msg)
        now = time.monotonic()
        if ui.page != "capturing" or self.buffer is None or now < self.next_at:
            return
        try:
            jpg = bytes(frame.to_jpeg(quality=85).to_bytes())
            if (
                not 4 <= len(jpg) <= 512 * 1024
                or len(self.buffer) + 4 + len(jpg) > 12 * 1024**2
                or now - self.start > self.capture_seconds + 4
            ):
                raise ValueError
            if self.source == "video":
                self.buffer.extend(len(jpg).to_bytes(4, "big"))
                self.buffer.extend(jpg)
        except Exception:
            self.buffer = None
            self.message = "采集失败，请重新录入"
            ui.page = "profile"
            return
        self.count += 1
        self.next_at = self.start + self.count / 5
        if self.source == "video" and self.count < self.capture_seconds * 5:
            return
        self.submit(ui, jpg if self.source != "video" else None)

    def submit(self, ui, photo):
        ui.page = "saving"
        data, self.buffer = self.buffer, None
        self.applying = False
        self.client = None if self.local else ui.link.client
        self.progress = 0
        self.phase = "select"
        assistant = self.assistant if photo is None else None
        self.cancelled.clear()

        def submit():
            try:
                if self.local:
                    self.result = edge.enroll(
                        self.path.parent,
                        data,
                        lambda v: setattr(self, "progress", v),
                        self.cancelled,
                        self.selected["id"],
                        replace=self.replacing,
                        align_faces=ui.modes.align_faces,
                        light=self.light,
                        photo=photo,
                        photo_point=self.point,
                        assistant=assistant,
                        phase=lambda value: setattr(self, "phase", value),
                        portrait=self.vertical,
                    )
                else:
                    self.result = self.client.enroll(data, self.selected.get("mac_id"))
            except Exception as exc:
                print("Identity enrollment", type(exc).__name__, flush=True)
                self.result = {"status": "failed" if self.local else "network"}
            finally:
                data.clear()

        self.worker = threading.Thread(
            target=submit, name="local-enroll" if self.local else "mac-enroll", daemon=True
        )
        self.worker.start()

    def draw(self, ui, frame):
        mac = bool(ui.link and ui.link.connected and ui.modes.mode == "mac")
        if ui.page == "profiles":
            ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
            ui.text(138, 18, "宠物档案", ui.white)
            if any(r.get("local") for r in self.rows):
                ui.button(252, 10, 136, 42, "今日吃喝", "digest", "drinking", 0, r=21, size="sm")
            if self.valid:
                ui.button(398, 10, 134, 42, "新建档案", "create", primary=True, r=21, size="sm")
            if self.rows and self.message:
                ui.text(20, 376, self.message, ui.water, size="sm")
            if not self.rows:
                ui.panel(20, 118, 600, 194, ui.card, r=20, border=ui.line)
                ui.icon("paw", 42, 146, size=28, color=ui.amber, bg=ui.card)
                ui.text(80, 148, self.message or "还没有宠物档案", ui.white)
                ui.text(80, 182, "建立本机档案后，可离线识别猫狗身份", ui.muted, size="sm")
                if self.valid:
                    ui.button(42, 224, 240, 62, "新建第一份档案", "create", primary=True, r=20)
            for i, row in enumerate(self.rows[self.offset : self.offset + 4]):
                x, y = 14 + i % 2 * 310, 78 + i // 2 * 148
                sp = row["species"]
                accent = ui.amber if sp == "cat" else ui.water
                enrolled = "mac_id" in row or row.get("local")
                ui.button(x, y, 300, 134, "", "profile", row, r=20, border=accent if enrolled else ui.line)
                ui.panel(x + 14, y + 16, 48, 48, ui.bg, r=24, border=accent)
                ui.icon(sp, x + 26, y + 28, size=24, color=accent, bg=ui.bg)
                ui.text(x + 72, y + 18, display_name(row), ui.white)
                ui.text(x + 72, y + 48, SPECIES[sp], accent, size="sm")
                if row.get("local"):
                    drinks, meals = ui.modes.records.today(row["id"])
                    if drinks or meals:
                        ui.text(x + 102, y + 48, f"饮水 {drinks} · 进食 {meals}", ui.water, size="sm")
                ui.canvas.draw_line(x + 14, y + 86, x + 286, y + 86, ui.line, thickness=1)
                ui.text(
                    x + 16,
                    y + 98,
                    status_label(row),
                    ui.mint if enrolled else ui.muted,
                    size="sm",
                )
            if self.offset:
                ui.button(14, 408, 110, 54, "上一页", "profiles_page", self.offset - 4, r=20, size="sm")
            if mac:
                ui.button(136, 408, 368, 54, "Mac 档案与观察记录", "pets", r=20, icon="paw", size="sm")
            if self.offset + 4 < len(self.rows):
                ui.button(516, 408, 110, 54, "下一页", "profiles_page", self.offset + 4, r=20, size="sm")
        elif ui.page == "create":
            ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
            ui.text(138, 18, "编辑档案" if self.editing else "新建档案", ui.white)
            ui.text(16, 98, "物种", ui.muted, size="sm")
            if self.editing and (
                self.selected.get("local") or self.selected.get("mac_id") or self.selected.get("legacy")
            ):
                ui.text(104, 96, SPECIES[self.species] + "  ·  已录入身份", ui.mint)
            else:
                for i, (k, v) in enumerate(SPECIES.items()):
                    ui.button(
                        102 + 194 * i,
                        80,
                        180,
                        56,
                        v,
                        "species",
                        k,
                        primary=self.species == k,
                        r=18,
                        icon=k,
                    )
            ui.text(16, 172, "昵称", ui.muted, size="sm")
            ui.button(102, 154, 360, 56, self.name or "输入昵称", "keys", 0, r=16)
            ui.button(474, 154, 150, 56, "键盘", "keys", 2, r=16)
            for i, name in enumerate(PRESETS):
                ui.button(
                    14 + i % 4 * 155,
                    228 + i // 4 * 68,
                    146,
                    58,
                    name,
                    "preset",
                    name,
                    primary=name == self.name,
                    r=16,
                )
            ui.text(
                18,
                418,
                self.message or ("仅修改本机档案" if self.editing else "可稍后录入身份"),
                ui.water,
                size="sm",
            )
            ui.button(378, 396, 246, 66, "保存档案", "store_profile", primary=True, r=22)
        elif ui.page == "keys":
            ui.text(112, 18, self.name or "输入昵称", ui.amber)
            ui.button(358, 10, 82, 42, "删除", "erase", r=21, danger=True, size="sm")
            ui.button(448, 10, 86, 42, "完成", "done", primary=True, r=21, size="sm")
            for i, k in enumerate(KEYS[self.keyboard]):
                ui.button(10 + (i % 9) * 70, 78 + (i // 9) * 76, 62, 66, k, "char", k, r=14)
            for i, title in enumerate(("常用字", "更多字", "ABC", "abc")):
                ui.button(
                    12 + 156 * i,
                    398,
                    146,
                    62,
                    title,
                    "keys",
                    i,
                    primary=i == self.keyboard,
                    r=18,
                    size="sm",
                )
        elif ui.page == "profile":
            row = self.selected
            local = row.get("local")
            cat = row["species"] == "cat"
            accent = ui.amber if cat else ui.water
            ready = bool(row.get("mac_id"))
            ui.icon(row["species"], 112, 20, size=20, color=accent, bg=ui.bg)
            ui.text(138, 18, "宠物档案", ui.white)
            ui.button(398, 10, 134, 42, "档案管理", "manage", r=21, size="sm")
            ui.panel(16, 78, 152, 146, ui.card, r=20, border=accent)
            if self.portrait:
                ui.canvas.draw_image(
                    92 - self.portrait.width() // 2, 151 - self.portrait.height() // 2, self.portrait
                )
            else:
                ui.icon(row["species"], 68, 122, size=48, color=accent, bg=ui.card)
                ui.text(56, 182, "已建档" if local else "Mac" if ready else "待录入", ui.muted, size="sm")
            ui.text(186, 86, display_name(row) + " · " + SPECIES[row["species"]], ui.white)
            ui.text(186, 130, status_label(row), ui.mint, size="sm")
            if local:
                ui.text(186, 168, sample_label(self.report), ui.white, size="sm")
                ui.button(474, 146, 150, 56, "建档质量", "quality", r=18, size="sm")
                if ui.modes.records.items(row["id"]):
                    ui.button(474, 80, 150, 54, "事件回看", "recent", 0, r=18, size="sm")
            ui.panel(16, 236, 608, 44, ui.card, r=14, border=ui.line)
            ui.text(
                30,
                249,
                self.message
                or (
                    advice(self.report, row["species"])
                    if local
                    else "旧档已停用，请重新拍摄建立 V2 档案"
                    if row.get("legacy")
                    else "一次拍一只，正脸和全身都要清晰"
                ),
                ui.water,
                size="sm",
            )
            if local:
                ui.button(
                    16,
                    294,
                    296 if mac and ready else 608,
                    62,
                    "V2 补录或重建" if cat else "重新视频建档",
                    "capture_local",
                    r=18,
                )
                ui.button(16, 374, 296, 76, "本机识别", "use_local", primary=True, r=22, icon="paw")
            elif self.offline:
                ui.button(
                    16,
                    374,
                    296,
                    76,
                    "本机 V2 建档" if cat else "本机录入",
                    "capture_local",
                    primary=True,
                    r=22,
                    icon="paw",
                )
            if mac and ready:
                ui.button(328, 294, 296, 62, "Mac 重新建档", "capture", r=18)
                ui.button(328, 374, 296, 76, "今日记录", "day", row["mac_id"], None, 1, primary=True, r=22)
            elif mac:
                ui.button(328, 374, 296, 76, "Mac 录入", "capture", r=22)
            elif local:
                ui.button(328, 374, 296, 76, "身份与行为", "linked_profile", r=22)
            else:
                ui.button(328, 374, 296, 76, "推理设置", "settings", r=22, icon="sliders")
        elif ui.page == "manage":
            row = self.selected
            ui.text(112, 18, "档案管理", ui.white)
            ui.text(20, 84, display_name(row) + " · " + SPECIES[row["species"]], ui.amber)
            ui.button(20, 138, 290, 70, "编辑档案", "edit_profile", r=18)
            if self.offline:
                ui.button(
                    330,
                    138,
                    290,
                    70,
                    "V2 照片或视频"
                    if row["species"] == "cat"
                    else "重新视频建档"
                    if row.get("local")
                    else "本机视频建档",
                    "capture_local",
                    r=18,
                )
            if row.get("local") or row.get("legacy"):
                ui.button(20, 230, 290, 70, "清除本机身份", "remove", True, r=18, danger=True)
            if mac and row.get("mac_id"):
                ui.button(330, 230, 290, 70, "Mac 重新建档", "capture", r=18)
            history = bool(ui.modes.records.items(row["id"]))
            ui.button(20, 358, 290 if history else 600, 72, "移除本机档案", "remove", False, r=20, danger=True)
            if history:
                ui.button(330, 358, 290, 72, "清除事件", "clear_history", r=20, danger=True)
        elif ui.page == "clear_history":
            ui.text(112, 18, "清除本机事件", ui.coral)
            ui.text(22, 128, f"清除「{display_name(self.selected)}」的事件和关键帧？", ui.white)
            ui.text(22, 198, "保留身份特征，清除的记录无法恢复。", ui.muted, size="sm")
            ui.button(20, 350, 290, 74, "取消", "back", r=20)
            ui.button(330, 350, 290, 74, "确认清除", "clear_now", r=20, danger=True)
        elif ui.page == "remove":
            ui.text(112, 18, "清除身份" if self.clear_only else "移除档案", ui.coral)
            ui.panel(20, 86, 600, 220, ui.card, r=20, border=ui.coral)
            ui.text(40, 114, display_name(self.selected) + " · " + SPECIES[self.selected["species"]], ui.white)
            ui.text(
                40,
                168,
                "删除新旧特征和照片，保留昵称"
                if self.clear_only and self.selected.get("legacy")
                else "删除本机特征和照片，保留昵称"
                if self.clear_only
                else "删除这份本机档案及其身份样本",
                ui.white,
            )
            ui.text(40, 224, "同时删除本机事件及关键帧，Mac 数据不受影响", ui.coral, size="sm")
            ui.button(20, 344, 276, 72, "取消", "back", primary=True, r=22)
            ui.button(
                316,
                344,
                304,
                72,
                "确认清除" if self.clear_only else "确认移除",
                "delete_profile",
                r=22,
                danger=True,
            )
        elif ui.page == "link_profile":
            ui.text(112, 18, "管理 Mac 档案", ui.white)
            ui.panel(20, 86, 600, 220, ui.card, r=20, border=ui.line)
            ui.text(40, 114, self.linking["name"] + " · " + SPECIES[self.linking["species"]], ui.amber)
            locked = self.conflict and (
                self.conflict.get("mac_id")
                or any(self.linking[k] != self.conflict[k] for k in ("name", "species"))
            )
            if locked:
                ui.text(40, 178, "本机有同名档案，请先核对", ui.water)
            else:
                ui.text(
                    40,
                    174,
                    "确认与本机的同名宠物是同一只？" if self.conflict else "在松果上添加这份档案的入口",
                    ui.white,
                )
                ui.text(40, 228, "只关联记录，身份样本仍保存在 Mac", ui.muted, size="sm")
                ui.button(20, 346, 600, 72, "确认关联", "link_confirm", primary=True, r=22)
        elif ui.page == "distinct":
            other = self.pending["similar"].split("/")[-1]
            other = next((display_name(r) for r in self.rows
                          if r["species"] == "cat" and r["name"] == other), other)
            ui.text(116, 18, "核对相似档案", ui.white)
            ui.panel(16, 88, 608, 234, ui.card, r=18, border=ui.amber)
            ui.text(36, 116, f"与「{other[:8]}」相似", ui.amber)
            ui.text(36, 172, f"确认「{display_name(self.selected)}」是另一只猫吗？", ui.white)
            ui.text(36, 242, "如果是同一只，请放弃并从原档案补录。", ui.muted, size="sm")
            ui.button(16, 370, 280, 72, "放弃本次", "discard_candidate", r=20)
            ui.button(312, 370, 312, 72, "是另一只，单独建档", "distinct", r=20, primary=True)
        elif ui.page == "rescue":
            ui.text(114, 18, "请选择只有目标猫的照片", ui.white)
            if self.still:
                ui.canvas.draw_image(320 - self.still.width() // 2, 210 - self.still.height() // 2, self.still)
            ui.button(14, 176, 114, 64, "上一张", "choose_still", -1, r=18, size="sm")
            ui.button(512, 176, 114, 64, "下一张", "choose_still", 1, r=18, size="sm")
            ui.text(204, 356, f"视频未通过 · {self.index + 1} / {len(self.stills)}", ui.amber, size="sm")
            ui.button(16, 394, 240, 68, "重新采集", "capture_local", r=18)
            ui.button(272, 394, 352, 68, "用此照片在本机建档", "use_still", r=18, primary=True)
        elif ui.page == "assist_consent":
            count = 10 if ui.modes.align_faces else FAST_SECONDS
            ui.text(114, 18, "本次视频辅助建档", ui.white)
            ui.panel(16, 88, 608, 244, ui.card, r=18, border=ui.line)
            ui.text(36, 114, self.assistant.host[:52], ui.water, size="sm")
            ui.text(36, 162, f"发送 {count} 张无声画面，不含昵称和原档案", ui.white)
            ui.text(36, 222, "对方临时处理画面，特征返回松果后由你确认", ui.muted, size="sm")
            ui.text(36, 268, "连接失败会在本机继续处理", ui.mint, size="sm")
            ui.button(16, 370, 208, 72, "返回", "back", r=18)
            ui.button(240, 370, 384, 72, "允许本次并采集", "assist_ok", r=18, primary=True)
        elif ui.page in ("quality", "review_profile", "rejected"):
            self.show_quality(ui)
        elif ui.page == "capture" and self.local and self.selected["species"] == "cat":
            mode = "完整 V2" if ui.modes.align_faces else "快速 V2"
            ui.icon("cat", 112, 20, size=20, color=ui.amber, bg=ui.bg)
            ui.text(138, 18, mode + " · 本机建档", ui.white)
            ui.text(22, 82, "拍摄「" + display_name(self.selected) + "」的正脸和全身", ui.white)
            ui.text(22, 122, "彩色选日间，红外灰度选夜视", ui.muted, size="sm")
            for i, (value, title) in enumerate((("auto", "自动"), ("day", "日间"), ("night", "夜视"))):
                ui.button(
                    20 + 204 * i,
                    154,
                    192,
                    58,
                    title,
                    "light",
                    value,
                    primary=self.light == value,
                    r=18,
                )
            ui.text(22, 238, "视频处理位置", ui.muted, size="sm")
            for i, (host, title) in enumerate(((None, "本机"), (self.mac_helper, "Mac 辅助"),
                                                (ui.modes.remote, "私有服务器"))):
                if i and not host:
                    ui.text(44 + 204 * i, 298, ("Mac" if i == 1 else "服务器") + "未配对",
                            ui.muted, size="sm")
                    continue
                ui.button(20 + i * 204, 276, 192, 58, title, "helper", host,
                          primary=self.assistant is host, r=18, size="sm")
            ui.button(20, 370, 292, 76, "本机拍照", "take_photo", primary=True, r=22, icon="paw")
            seconds = 10 if ui.modes.align_faces else FAST_SECONDS
            ui.button(328, 370, 292, 76, f"录 {seconds} 秒视频", "record_profile", r=22)
        elif ui.page == "photo_capture":
            ui.buttons.clear()
            ui.canvas = frame
            ui.panel(12, 10, 616, 46, ui.bg, r=23, border=ui.amber, glass=True)
            ui.icon("cat", 28, 22, size=22, color=ui.amber, bg=None if ui._rgba_ok else ui.bg)
            ui.text(60, 23, "多猫同框时，直接点击目标猫脸拍照", ui.white, size="sm")
            ui.buttons.append((0, 60, 640, 336, "target_photo", ()))
            ui.button(14, 404, 180, 64, "返回", "back", r=32, icon="back", glass=True)
            ui.button(306, 404, 320, 64, "单猫拍照", "snap", primary=True, r=32, icon="paw")
        elif ui.page == "capture":
            ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
            ui.text(138, 18, "重新视频建档" if self.replacing else "录入身份", ui.white)
            ui.panel(20, 84, 600, 240, ui.card, r=20, border=ui.line)
            ui.text(40, 108, "镜头只对准「" + display_name(self.selected) + "」", ui.amber)
            ui.text(40, 152, "拍清正脸和侧身，四周留出边缘", ui.white)
            if self.local:
                ui.text(40, 204, "采集 10 秒，仅在本机处理", ui.white, size="sm")
                ui.checkbox(self.vertical, "竖屏取景", "vertical", 420, 188, 170, h=48)
                ui.text(
                    40,
                    244,
                    "请让整只狗留在中央竖框内" if self.vertical
                    else "确认前保留旧样本" if self.replacing else "身份特征和照片留在设备上",
                    ui.muted,
                    size="sm",
                )
            else:
                ui.text(40, 204, "采集 10 秒无声画面，发送到已配对的 Mac", ui.white, size="sm")
                ui.text(
                    40,
                    244,
                    "确认后仅替换 Mac 身份样本"
                    if self.replacing
                    else "只在 Mac 保留身份特征和档案照片",
                    ui.muted,
                    size="sm",
                )
            ui.button(20, 356, 214, 74, "取消", "back", r=22)
            ui.button(250, 356, 370, 74, "同意并开始采集", "record_profile", primary=True, r=22, icon="play")
        elif ui.page == "capturing":
            ui.buttons.clear()
            ui.canvas = frame
            if self.vertical:
                ui.canvas.draw_rect(185, 60, 270, 360, ui.water, thickness=2)
            fraction = self.count / (self.capture_seconds * 5)
            cue = "拍清正脸" if fraction < 1 / 3 else "缓慢换个角度" if fraction < 2 / 3 else "退后拍全身"
            ui.panel(12, 10, 480, 48, ui.bg, r=24, border=ui.amber, glass=True)
            ui.icon("paw", 28, 24, size=20, color=ui.amber, bg=None if ui._rgba_ok else ui.bg)
            ui.text(58, 22, f"{cue} · 剩余 {self.capture_seconds - self.count // 5} 秒", ui.white)
            ui.button(504, 10, 124, 48, "取消", "cancel_capture", r=24, danger=True, glass=True, size="sm")
            ui.panel(16, 444, 608, 20, ui.bg, r=10, border=ui.line, glass=True)
            ui.progress_bar(20, 448, 600, 12, fraction, fill=ui.amber, track=ui.card)
        elif ui.page == "saving":
            ui.buttons.clear()
            ui.panel(0, 0, 640, 480, ui.bg)
            ui.icon("brand", 296, 86, size=48, color=ui.amber, bg=ui.bg)
            if self.applying:
                ui.text(204, 210, "正在更新身份档案…", ui.amber)
            elif self.local:
                ui.text(
                    160,
                    162,
                    "正在停止…" if self.cancelled.is_set() else f"正在录入身份 · {self.progress}%",
                    ui.white,
                )
                if self.selected["species"] == "cat" and not self.cancelled.is_set():
                    ui.text(
                        148,
                        200,
                        "正在辅助提取身份特征" if self.phase == "assist"
                        else "正在与本机档案核对" if self.phase == "checking"
                        else "辅助不可用，已转为本机处理" if self.phase == "fallback"
                        else "正在逐帧对齐猫脸"
                        if ui.modes.align_faces
                        else "正在挑选清晰画面"
                        if self.source == "video" and self.progress < 20
                        else "正在提取 V2 身份特征",
                        ui.muted,
                        size="sm",
                    )
                ui.progress_bar(60, 246, 520, 14, min(100, self.progress) / 100.0, fill=ui.amber, track=ui.card)
                if not self.cancelled.is_set():
                    ui.button(224, 326, 192, 64, "取消录入", "cancel_enroll", r=22, danger=True)
            else:
                ui.text(176, 204, "Mac 正在检查身份特征…", ui.amber)

    def show_quality(self, ui):
        row = self.selected
        if ui.page == "rejected":
            report = self.rejected
            ui.text(112, 18, "未通过建档检查", ui.coral)
            ui.panel(20, 82, 600, 248, ui.card, r=20, border=ui.coral)
            ui.text(38, 108, rejection(report), ui.white)
            ui.text(38, 158, f"有效 {report.get('valid', 0)} 帧 · 可用 {report.get('samples', 0)} 份", ui.amber)
            ui.text(
                38,
                206,
                "V2 照片需 1 帧，视频至少 2 帧清晰画面"
                if report.get("v2")
                else "建档至少需要 8 帧有效画面和 5 份样本",
                ui.muted,
                size="sm",
            )
            ui.text(38, 266, "原档案未改动", ui.mint, size="sm")
            ui.button(
                20,
                366,
                600,
                74,
                "重新采集",
                "capture_local" if self.local else "capture",
                primary=True,
                r=22,
                icon="paw",
            )
            return
        review = ui.page == "review_profile"
        report = self.pending["quality"] if review else self.report
        ui.icon("paw", 112, 20, size=20, color=ui.amber, bg=ui.bg)
        ui.text(
            138,
            18,
            "本机采集结果" if review and self.local else "Mac 采集结果" if review else "建档质量",
            ui.white,
        )
        photo = self.preview if review else self.portrait
        ui.panel(16, 78, 608, 286, ui.card, r=20, border=ui.line)
        x = 186 if photo else 34
        if photo:
            ui.panel(28, 92, 144, 134, ui.bg, r=14, border=ui.amber)
            ui.canvas.draw_image(100 - photo.width() // 2, 159 - photo.height() // 2, photo)
        ui.text(x, 96, display_name(row) + " · " + SPECIES[row["species"]], ui.white)
        ui.text(x, 138, sample_label(report), ui.amber)
        if report.get("v2"):
            mode = "完整 V2" if report.get("aligned") else "快速 V2"
            ui.text(x, 180, f"{mode} · 有效 {report['valid']}/{report['processed']} 帧", ui.muted, size="sm")
            via = "辅助建档" if report.get("assisted") else "已转本机" if report.get("fallback") else "本机处理"
            ui.text(34, 240, f"{via}   日间 {report['day']} 份   夜视 {report['night']} 份", ui.muted, size="sm")
        elif "valid" in report:
            ui.text(
                x,
                180,
                f"本次有效 {report['valid']}/{report['processed']} 帧"
                if review
                else f"最近有效 {report['valid']}/{report['processed']} 帧",
                ui.muted,
                size="sm",
            )
            counts = report.get("qc", {})
            ui.text(
                34,
                240,
                "过滤 · 模糊 {}  过小 {}  截断 {}  暗帧 {}".format(
                    *(counts.get(k, 0) for k in ("blurry", "too_small", "truncated", "outro_dark"))
                ),
                ui.muted,
                size="sm",
            )
        else:
            ui.text(34, 240, "旧档案未记录有效帧和过滤数量", ui.muted, size="sm")
        ui.text(34, 276, advice(report, row["species"]), ui.water, size="sm")
        if review:
            ui.text(
                34,
                316,
                (
                    "确认是同一只再补录，替换会移除原样本"
                    if self.local
                    else "确认后替换旧样本，保留 Mac 记录"
                )
                if self.replacing
                else "与已有猫咪相似，请核对后再建档" if self.pending.get("similar")
                else ("请核对照片中的宠物再保存" if report.get("v2") else "确认画面中只有这只宠物再保存"),
                ui.white,
                size="sm",
            )
            ui.button(16, 386, 174, 72, "放弃本次", "discard_candidate", r=20, danger=True)
            if self.local and self.replacing:
                ui.button(202, 386, 210, 72, "补录样本", "save_candidate", True, primary=True, r=20)
            ui.button(
                424,
                386,
                200,
                72,
                "替换旧档" if self.replacing else "核对档案" if self.pending.get("similar") else "确认建档",
                "save_candidate",
                False,
                primary=not self.replacing,
                r=20,
            )
        else:
            ui.text(
                34,
                316,
                f"上次补录新增脸部 {report['added_face']} 份、身体 {report['added_bodies']} 份"
                if report.get("v2") and "added_face" in report and "added_bodies" in report
                else "不同光照的样本分开识别"
                if report.get("v2")
                else "建档至少需要 8 帧有效画面和 5 份样本",
                ui.muted,
                size="sm",
            )
            ui.button(
                16,
                386,
                608,
                72,
                "V2 补录或重建" if report.get("v2") else "重新视频建档",
                "capture_local",
                primary=True,
                r=22,
                icon="paw",
            )
