# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-a63fb853dbf6fdab
"""Offline terminal inference. All inputs, weight checks and galleries are local to this app."""

import gc
import hashlib
import importlib.util
import json
import math
import sys
import threading
import time
import zipfile
from collections import Counter
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from .tracking import BoxTracks
else:
    from tracking import BoxTracks

KEYS = {"cat": "cat_identity_v2", "dog": "dog_identity"}
ARCHIVES = {"cat": "cat_v2", "dog": "dog"}
V2_FORMAT = "cat_v2_avito384_pet512_ecpose1"
WEIGHTS = ("petreid", "avito", "ecpose")
GROUP = "local"
HINT_BAND = 0.05
LOCK = threading.Lock()
NPU = threading.Lock()
CHECKED = set()
VERIFY_LOCK = threading.Lock()
FAST_SIZE = 182
# Only these query graphs have been checked against the deployed external FP32 weights.
FAST_GRAPHS = {
    "avito": (
        "0b3fe35724f0f7a7485b24e3d01ad982a7d436dd0ecf4a55fbb5e2bae7d24adf",
        "47db54d97dcb1ddbeb3c5faeab8db0853d3c1c8b441e697c6b21933e436a72d3",
    ),
    "petreid": (
        "651ac6d502439df93d73d0de825cc51b487066ba71c55d92a3258dca60b74750",
        "3e86f79c6c2e07d2210d1c1cd5b747ccbded109cd05a7282e1a66c35e519be87",
    ),
}


@lru_cache(maxsize=1)
def _lap_solver():
    # Import only SciPy's assignment extension on the 447 MiB Linux partition.
    try:
        scipy = Path(importlib.util.find_spec("scipy").origin).parent
        lib = next((scipy / "optimize").glob("_lsap.*.so"))
        spec = importlib.util.spec_from_file_location("_lsap", lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.linear_sum_assignment
    except (AttributeError, ImportError, StopIteration, OSError):
        from scipy.optimize import linear_sum_assignment as solve

        return solve


def linear_sum_assignment(costs):
    return _lap_solver()(costs)


def available(folder):
    root = folder / "private"
    return (
        not root.is_symlink()
        and not (root / "v2").is_symlink()
        and all(
            (root / name).is_file() and not (root / name).is_symlink()
            for name in (
                "vision.zip",
                "npu/active.json",
                *(f"v2/{key}.{ext}" for key in WEIGHTS for ext in ("onnx", "data")),
            )
        )
    )


def _verify(path, expected):
    info = path.stat()
    if path.is_symlink() or info.st_mode & 0o077:
        raise ValueError("本机模型文件权限异常")
    sig = (path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, expected)
    with VERIFY_LOCK:
        if sig not in CHECKED:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("身份模型校验未通过")
            CHECKED.add(sig)


def prepare_fast_models(folder):
    """Verify only static files while previewing. Inference still checks each file before use."""
    root = folder / "private"
    pkg = root / "vision.zip"
    if not available(folder) or pkg.stat().st_mode & 0o077:
        return
    try:
        with zipfile.ZipFile(pkg) as bundle:
            files = json.loads(bundle.read("petbot_edge/identity.json"))[KEYS["cat"]]["model_files"]
        _detectors(root)
        for name in ("petreid", "avito"):
            for ext in ("onnx", "data"):
                file = root / "v2" / f"{name}.{ext}"
                _verify(file, files[file.name])
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile):
        print("Deferred offline model checks", flush=True)


def _detectors(root):
    directory = root / "npu"
    marker = directory / "active.json"
    if directory.is_symlink() or marker.is_symlink():
        raise ValueError("检测模型目录无效")
    if not marker.exists():
        return {}
    manifest = json.loads(marker.read_text())
    if set(manifest) not in ({"body", "face"}, {"pets"}, {"body", "face", "pets"}):
        raise ValueError("本机检测器配置无效")
    for name, files in manifest.items():
        for ext in ("axmodel", "mud", "json"):
            _verify(directory / f"{name}.{ext}", files[ext])
    return {name: str(directory / f"{name}.mud") for name in manifest}


def session_options(ort):
    # Do not duplicate file-backed weights in a heap prepack or keep ECPose's peak arena.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return options


def _query_models(config):
    # A camera upgraded without the optional pair keeps using both standard graphs.
    changes = {}
    for field in ("embedding_model", "face_embedding_model"):
        src = Path(config[field])
        dst = src.with_name(src.stem + "-fast.onnx")
        data_sha, graph_sha = FAST_GRAPHS[src.stem]
        if config["model_files"][src.with_suffix(".data").name] != data_sha or not dst.exists():
            return config
        try:
            _verify(dst, graph_sha)
        except (OSError, ValueError):
            print("Invalid fast graph, using standard V2 inputs", flush=True)
            return config
        changes[field] = str(dst)
    return dict(config, **changes)


def _query_input(x):
    import cv2

    # Preserve the V2 crop and normalization before reducing the number of transformer patches.
    return cv2.resize(x, (FAST_SIZE, FAST_SIZE), interpolation=cv2.INTER_AREA)


def face_encoder(config, base):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from petbot_edge.runners.identity_embedding import l2_normalize
    from PIL import Image

    stopped = config.get("stop_requested", lambda: False)

    class Pose:
        """Interrupt the long ECPose forward pass when the user stops the camera or cancels."""

        def __init__(self, session):
            self.session = session

        def run(self, names, inputs):
            options = ort.RunOptions()
            finished = threading.Event()

            def monitor():
                while not finished.wait(0.15):
                    if stopped():
                        options.terminate = True
                        return

            watcher = threading.Thread(target=monitor, name="pose-stop", daemon=True)
            watcher.start()
            try:
                return self.session.run(names, inputs, options)
            except Exception:
                if stopped():
                    raise ValueError("本机识别已停止") from None
                raise
            finally:
                finished.set()
                watcher.join()
                release_memory()

    class Encoder(base):
        def __init__(self):
            def cpu(key):
                return ort.InferenceSession(
                    config[key], sess_options=session_options(ort), providers=["CPUExecutionProvider"]
                )

            self.model = cpu("face_embedding_model")
            self.pose = Pose(cpu("landmark_model")) if config["align_faces"] else None

        def landmarks(self, frame):
            if stopped():
                raise ValueError("本机识别已停止")
            return super().landmarks(frame) if self.pose is not None else []

        def vectors(self, views):
            # Exact BitImageProcessor path for the lab's 224-square BGR views, one at a time.
            vectors = []
            for view in views:
                if stopped():
                    raise ValueError("本机识别已停止")
                image = Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                resized = image.resize((256, 256), Image.Resampling.BICUBIC)
                x = np.asarray(resized, dtype=np.float32)[16:240, 16:240] / np.float32(255)
                x -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
                x /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
                if self.model.get_inputs()[0].shape[2] == FAST_SIZE:
                    x = _query_input(x)
                cls = self.model.run(["cls"], {"images": x.transpose(2, 0, 1)[None]})[0]
                if cls.shape != (1, 384) or not np.isfinite(cls).all():
                    raise ValueError("猫脸特征输出异常")
                vectors.append(l2_normalize(cls))
            return vectors

    return Encoder()


def embedding(path, preprocess):
    import onnxruntime
    from petbot_edge.runners.identity_embedding import IdentityEmbedding

    onnxruntime.disable_telemetry_events()

    class CPU(IdentityEmbedding):
        def __init__(self):
            super().__init__(path, "cpu", preprocess=preprocess)
            self.reduced = self.height == self.width == FAST_SIZE
            if self.reduced:
                self.height = self.width = 224

        def _preprocess(self, crop):
            x = super()._preprocess(crop)
            if self.reduced:
                return _query_input(x[0].transpose(1, 2, 0)).transpose(2, 0, 1)[None]
            return x

        @staticmethod
        def _resolve_torch_target(device):
            # Do not import the entire Torch runtime just to probe CUDA or Metal on the AX630C.
            return None, ""

        def extract_batch(self, crops, max_batch_size=1):
            return [self.extract(crop) for crop in crops]

    return CPU()


class Detector:
    """Adapt board NPU models to the lab runner's box interface."""

    def __init__(self, path, task):
        from ax_detector import AxDetector, OnnxDetector

        if task != "detect":
            raise ValueError("不支持的本机检测器")
        self.ax = OnnxDetector(path) if Path(path).suffix == ".onnx" else AxDetector(path)

    def predict(self, frame, **options):
        with NPU:
            return self.ax.predict(frame, **options)


def _nearest_samples(feature, category):
    """Use several nearby views so a single supplemental picture cannot become the prototype."""
    import numpy as np
    from petbot_edge.runners.identity_embedding import l2_normalize

    samples = category["samples"]
    if len(samples) <= 4:
        return category
    views = samples[np.argsort(samples @ feature)[-4:]]
    return dict(samples=views, prototype=l2_normalize(views.mean(axis=0)))


class _DogSupport:
    """Body-only dogs need repeat evidence. Do not apply this to archive duplicate checks."""

    def _identity(self, observations, *, allow_cold_start=False):
        info = super()._identity(observations, allow_cold_start=allow_cold_start)
        if allow_cold_start or not info["matched"]:
            return info
        target = info["pet_id"]
        scores = []
        for evidence in reversed(observations):
            values = evidence[0]
            if (not values or max(values, key=values.get) != target
                    or values[target] < self.threshold):
                break
            scores.append(values[target])
        # Averaging many low scores on a similar coat must not establish a name by itself.
        if len(scores) < 2 or max(scores) < self.instant_confirm_score:
            info.update(matched=False, pet_id=None, name=None, group=None,
                        reason="warming_up" if len(scores) < 2 else "insufficient_support")
        return info


class _FastViews:
    def _identity(self, observations, *, allow_cold_start=False):
        original = self.bank
        try:
            if self.light == "day" and len(self.tracker._tracks) == 1 and observations[-1][0]:
                self._select_views(observations)
            return super()._identity(observations, allow_cold_start=allow_cold_start)
        finally:
            # Tracking, scene changes and future queries must always see the entire gallery.
            self.bank = original

    def _select_views(self, history):
        from petbot_edge.runners.identity_gallery import observation_scores_with_branches

        scores, quality, branch, branches, color = history[-1][:5]
        best = max(scores, key=scores.get)
        if len(scores) > 1:
            key = branches[best]
            margin = self._gate_cfg["margin" if key == "dual" else key + "_margin"]
            if scores[best] - max(v for k, v in scores.items() if k != best) < margin:
                return
        obs = self.observations[-1]
        bank = {}
        for key, pet in self.bank.items():
            view = dict(pet)
            for field, category in (("body", "bodies"), ("face", "face")):
                if obs[field] is not None and category in pet:
                    view[category] = _nearest_samples(obs[field], pet[category])
            bank[key] = view
        refined, effective = observation_scores_with_branches(
            bank, obs["body"], obs["face"], obs["breed"],
            face_weight=self.face_weight, body_weight=self.body_weight, breed_filter=self.breed_filter,
        )
        if max(refined, key=refined.get, default=None) == best:
            self.bank = bank
            history[-1] = (refined, quality, branch, effective, color)


def create_runner(config, device="cpu"):
    from petbot_edge.runners.animal_identity import AnimalIdentityRunner
    from petbot_edge.runners.cat_identity_v2 import FORMAT, CatIdentityV2Runner

    if config["species"] not in KEYS or device != "cpu":
        raise ValueError("本机身份配置无效")
    cat = config["species"] == "cat"
    if cat and (
        config["runner"] != KEYS["cat"] or config.get("identity_version") != "v2" or FORMAT != V2_FORMAT
    ):
        raise ValueError("请安装多猫识别 V2.0")
    fields = ["embedding_model"]
    if cat:
        fields.append("face_embedding_model")
        if config["align_faces"]:
            fields.append("landmark_model")
    for field in fields:
        graph = Path(config[field])
        for file in (graph, graph.with_suffix(".data")):
            _verify(file, config["model_files"][file.name])
    if cat and not config["align_faces"] and "archive_light" not in config:
        class FastCatRunner(_FastViews, CatIdentityV2Runner):
            pass

        return FastCatRunner(_query_models(config), device)
    if not cat and not config.get("_enrolling"):
        class DogRunner(_DogSupport, AnimalIdentityRunner):
            pass

        return DogRunner(config, device)
    return (CatIdentityV2Runner if cat else AnimalIdentityRunner)(config, device)


def observation_runtime(folder):
    root = folder / "private"
    pkg = root / "vision.zip"
    if root.is_symlink() or pkg.is_symlink() or not pkg.is_file() or pkg.stat().st_mode & 0o077:
        raise ValueError("本机观察组件未安装")
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    return pkg


def environment(folder, *, align_faces=False):
    if not available(folder):
        raise ValueError("本机身份组件未安装")
    pkg = observation_runtime(folder)
    root = pkg.parent
    with zipfile.ZipFile(pkg) as bundle:
        models = json.loads(bundle.read("petbot_edge/identity.json"))
    data = root / "identities"
    data.mkdir(mode=0o700, exist_ok=True)
    if data.is_symlink():
        raise ValueError("档案目录无效")
    detectors = _detectors(root)
    return configure(root, data, models, detectors, align_faces)


def configure(root, data, models, detectors, align_faces):
    """Both enrollment hosts use the same preprocessing, class filters and V2 weights."""
    if set(detectors) != {"body", "face", "pets"} or set(models) != set(KEYS.values()):
        raise ValueError("本机 V2.0 检测组件不完整")
    generic = detectors["pets"]
    for species, k in KEYS.items():
        cfg = models[k]
        gallery = data / ARCHIVES[species]
        gallery.mkdir(mode=0o700, exist_ok=True)
        if gallery.is_symlink() or cfg["species"] != species:
            raise ValueError("身份路径无效")
        for field, key in zip(
            ("embedding_model", "face_embedding_model", "landmark_model"), WEIGHTS, strict=True
        ):
            if field != "embedding_model" and species != "cat":
                continue
            if cfg[field] != key + ".onnx":
                raise ValueError("身份权重路径异常")
            cfg[field] = str(root / "v2" / cfg[field])
        cfg.update(
            body_model=generic,
            face_model="",
            face_model_required=False,
            gallery_dir=str(gallery),
            gallery_group=GROUP,
            body_classes=[15 if species == "cat" else 16],
            body_suppress_classes=[16 if species == "cat" else 15],
            breed_labels_enabled=False,
            roi_detector="primary",
        )
        if species == "cat":
            cfg.update(
                align_faces=align_faces,
                _live_views=False,
                body_model=detectors["body"],
                face_model=detectors["face"],
                face_model_required=True,
                body_classes=None,
                body_suppress_classes=None,
                breed_labels_enabled=True,
                roi_detector="fallback",
                fallback_body_model=generic,
            )
    return SimpleNamespace(data=data, backends=models, device="cpu", owner="pineacam-local")


def archive_path(folder, row):
    return folder / "private" / "identities" / ARCHIVES[row["species"]] / GROUP / row["name"]


def _bound(directory, row):
    entry = directory / ".profile"
    try:
        return (
            not entry.is_symlink()
            and entry.resolve() == entry.absolute()
            and entry.read_text(encoding="ascii") == row["id"]
        )
    except (OSError, UnicodeError, RuntimeError):
        return False


def belongs_to_profile(folder, row):
    directory = archive_path(folder, row)
    if not _bound(directory, row):
        return False
    if row["species"] == "dog":
        return True
    info = directory / "archive_info.json"
    try:
        return (
            not info.is_symlink() and json.loads(info.read_text())["embedding_preprocess"] == V2_FORMAT
        )
    except (OSError, KeyError, ValueError, TypeError):
        return False


def legacy_archive(folder, row):
    if row["species"] == "cat":
        path = folder / "private" / "identities" / "cat" / GROUP / row["name"]
        if _bound(path, row):
            return path
    return None


def enroll(
    folder,
    packet,
    progress,
    cancelled,
    profile_id=None,
    *,
    replace=False,
    align_faces=False,
    photo=None,
    light="auto",
    photo_point=None,
    assistant=None,
    phase=None,
    portrait=False,
):
    from enrollment import enroll_clip

    with LOCK:
        if cancelled is not None and cancelled.is_set():
            return {"status": "cancelled"}
        env = environment(folder, align_faces=align_faces)
        env.backends[KEYS["cat"]]["stop_requested"] = lambda: (
            cancelled is not None and cancelled.is_set()
        )
        from petbot_edge.identity_archive import IdentityArchiveManager

        try:
            return enroll_clip(
                env,
                packet,
                IdentityArchiveManager,
                GROUP,
                KEYS,
                progress,
                cancelled,
                profile_id=profile_id,
                replace=replace,
                review=bool(profile_id),
                photo=photo,
                light=light,
                photo_point=photo_point,
                assistant=assistant,
                phase=phase,
                portrait=portrait,
            )
        finally:
            release_memory()


def supplement(folder, row, proposal):
    """Apply the lab's deduplication and sample caps only to a disposable copy."""
    import shutil

    from enrollment import archive_summary, fingerprint
    from petbot_edge.identity_archive import (
        IdentityArchiveManager,
        _load_category_samples,
    )

    with LOCK:
        if not belongs_to_profile(folder, row) or proposal.dest != archive_path(folder, row):
            raise ValueError("档案已变化")
        env = environment(folder)
        sp = row["species"]
        cfg = env.backends[KEYS[sp]]
        work = Path(proposal.temp.name)
        gallery = work / "gallery"
        dest = gallery / GROUP / row["name"]
        if fingerprint(proposal.dest) != proposal.revision:
            raise ValueError("档案已变化")
        shutil.copytree(proposal.dest, dest)
        before = archive_summary(dest)
        samples = {}
        for part in ("face", "bodies"):
            vectors, metadata = _load_category_samples(proposal.path, work.resolve(), part)
            samples[part] = [
                dict(meta, feature=vec) for vec, meta in zip(vectors, metadata, strict=True)
            ]
        manager = IdentityArchiveManager(work, env.backends, lambda _: None)
        try:
            added, _ = manager._merge_archive(
                gallery,
                dest,
                proposal.key[1],
                samples,
                None,
                merge_dedup_threshold=cfg["archive_merge_dedup_threshold"],
                embedding_model_name=Path(cfg["embedding_model"]).name,
                species=ARCHIVES[sp],
                embedding_preprocess=cfg["embedding_preprocess"],
                candidate_coat_color=json.loads((proposal.path / "archive_info.json").read_text()).get(
                    "coat_color"
                ),
            )
        finally:
            manager.close()
        if not added:
            proposal.discard()
            return {"status": "unchanged"}
        (dest / ".profile").write_text(row["id"], encoding="ascii")
        after = archive_summary(dest)
        report = dict(proposal.report, added=added)
        for part in ("face", "bodies"):
            report["added_" + part] = after[part] - before[part]
        (dest / "capture.json").write_text(json.dumps(report))
        proposal.path = dest
        proposal.report = archive_summary(dest)
        proposal.expected = fingerprint(dest)
        return proposal.confirm()


def release_memory():
    # Return freed ONNX arenas to Linux before the next model is loaded.
    import ctypes

    gc.collect()
    with suppress(AttributeError, OSError):
        ctypes.CDLL(None).malloc_trim(0)


def signature(frame):
    import cv2

    small = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(small, (3, 3), 0)


def zone_view(frame, zone):
    """One consistent field of view for detection, matching, prompts and evidence."""
    import cv2

    _, x, y = zone
    return cv2.resize(frame[y:y + 240, x:x + 320], (640, 480), interpolation=cv2.INTER_LINEAR)


def sample_jpeg(frame, zone):
    if zone is None:
        return bytes(frame.to_jpeg(quality=85).to_bytes())
    import cv2
    import numpy as np
    from maix import image

    rgb = frame if frame.format() == image.Format.FMT_RGB888 else frame.to_format(image.Format.FMT_RGB888)
    pixels = np.frombuffer(rgb.to_bytes(), np.uint8).reshape(480, 640, 3)
    view = cv2.cvtColor(zone_view(pixels, zone), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise OSError("局部画面采集失败")
    return encoded.tobytes()


def _thumbnail(frame, box):
    """Keep only a small in-memory view of the subject from the frame actually recognized."""
    from ax_detector import letterbox

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(round, box)
    crop = frame[max(y1, 0) : max(0, min(y2, h)), max(x1, 0) : max(0, min(x2, w))]
    if not crop.size:
        return None
    rgb, _ = letterbox(crop, 36)
    return rgb.tobytes()


def _identity_hints(subjects, species, profiles):
    """Return display aliases only. Never turn a near miss into an assigned identity."""
    claims = Counter()
    eligible = {}
    for subject in subjects:
        info = subject.actions["identity"]
        if info["matched"]:
            claims[info["pet_id"]] += 1
            continue
        ranked = info.get("candidates")
        if not ranked:
            continue
        score, threshold = info["score"], info["threshold"]
        if not (
            math.isfinite(score) and math.isfinite(threshold) and score >= threshold - HINT_BAND - 1e-9
        ):
            continue
        key = ranked[0]["pet_id"]
        claims[key] += 1
        if info.get("reason") != "below_threshold" or score >= threshold:
            continue
        if not key.startswith(GROUP + "/") or ranked[0]["score"] != score:
            continue
        if len(ranked) > 1:
            gap = score - ranked[1]["score"]
            if not math.isfinite(gap) or gap < info.get("candidate_margin", math.inf):
                continue
        alias = profiles.get((species, key.removeprefix(GROUP + "/")))
        if alias:
            eligible[subject.track_id] = (key, alias)
    return {track: alias for track, (key, alias) in eligible.items() if claims[key] == 1}


def needs_neighbors(runner, subjects):
    """A confirmed cat still needs its next real sample to survive a short occlusion."""
    return runner.continuity.anchor is not None or any(
        subject.actions["identity"].get("reason")
        in ("warming_up", "insufficient_support", "ambiguous_match", "identity_conflict")
        for subject in subjects
    )


class LocalObserver(threading.Thread):
    """Keep a bounded burst for V2 confirmation and continuity, then catch up to the live frame."""

    def __init__(self, folder, rows, *, align_faces=False, zone=None):
        super().__init__(name="local-identities", daemon=True)
        self.folder = folder
        self.align_faces = align_faces
        self.zone = zone
        self.profiles = {
            (r["species"], r["name"]): r.get("alias", r["name"]) for r in rows if r.get("local")
        }
        self.closed = threading.Event()
        self.ready = threading.Condition()
        self.tracks = None
        self.incoming = None
        self.cut_at = -1
        self.slot = None
        self.burst = []
        self.dog_sample_at = self.dog_sample = None
        self.next_sample = None
        self.remaining = 0
        self.results = {}
        self.status = "正在加载本机档案"
        self.error = False
        self.next_at = 0
        self.start()

    def publish(self, frame):
        now = time.monotonic()
        if now < self.next_at or self.closed.is_set():
            return
        self.next_at = now + 0.2
        jpg = sample_jpeg(frame, self.zone)
        with self.ready:
            if not self.closed.is_set():
                self.incoming = (now, jpg)
                self.ready.notify_all()

    def _detect(self, detector, options):
        import cv2
        import numpy as np

        visible = False
        try:
            while not self.closed.is_set():
                with self.ready:
                    self.ready.wait_for(lambda: self.closed.is_set() or self.incoming)
                    if self.closed.is_set():
                        return
                    sample, self.incoming = self.incoming, None
                stamp, jpg = sample
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
                boxes = detector.predict(frame, classes=[15, 16], **options)[0].boxes
                cut, _ = self.tracks.observe(frame, stamp, boxes, signature(frame))
                with self.ready:
                    if self.closed.is_set():
                        return
                    self.slot = sample
                    if cut or (visible and not boxes):
                        self.cut_at = stamp
                        self.results.clear()
                        self.burst.clear()
                        self.dog_sample_at = self.dog_sample = None
                        self.next_sample = None
                    elif self.next_sample is not None and stamp >= self.next_sample:
                        self.burst.append(sample)
                        self.remaining -= 1
                        self.next_sample = stamp + 0.75 if self.remaining else None
                    if self.dog_sample_at is not None and stamp >= self.dog_sample_at:
                        self.dog_sample = sample
                        self.dog_sample_at = None
                    visible = bool(boxes)
                    self.ready.notify_all()
        except Exception as exc:
            if not self.closed.is_set():
                self._fail(exc)

    def stop(self):
        with self.ready:
            self.closed.set()
            self.incoming = None
            self.slot = None
            self.burst.clear()
            self.dog_sample_at = self.dog_sample = None
            self.next_sample = None
            self.results.clear()
            self.ready.notify_all()

    def _fail(self, exc):
        print("Offline identity", type(exc).__name__, flush=True)
        self.status = "本机识别异常，请重新开始"
        self.error = True
        self.stop()

    def _recognize(self, sp, runner):
        import cv2
        import numpy as np
        from petbot_edge.runners.gemini_live import _same_scene

        last = None
        previous = None
        try:
            while not self.closed.is_set():
                with self.ready:
                    self.ready.wait_for(
                        lambda stamp=last: self.closed.is_set() or (self.slot and self.slot[0] != stamp)
                    )
                    if self.closed.is_set():
                        break
                    interrupted = last is not None and last < self.cut_at
                    if sp == "cat" and self.burst:
                        last, jpg = self.burst.pop(0)
                    elif sp == "dog" and self.dog_sample and self.slot[0] - last > 3:
                        last, jpg = self.dog_sample
                        self.dog_sample = None
                    else:
                        last, jpg = self.slot
                        if sp == "cat":
                            self.next_sample = last + 0.75
                            self.remaining = 3
                        else:
                            self.dog_sample_at = last + .75
                            self.dog_sample = None
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    if sp == "cat":
                        runner.reset_state()
                        previous = None
                    continue
                if sp == "dog" and interrupted:
                    runner.reset_state()
                if sp == "cat":
                    current = signature(frame)
                    if interrupted or (previous is not None and not _same_scene(previous, current)):
                        runner.reset_state()
                    previous = current
                found = []
                decisions = []
                subjects = runner.predict_at(frame, last)
                hints = _identity_hints(subjects, sp, self.profiles)
                for subject in subjects:
                    info = subject.actions["identity"]
                    name = self.profiles.get((sp, info["name"])) if info["matched"] else None
                    box = subject.bbox_xyxy
                    print(
                        "Offline decision",
                        sp,
                        (info.get("evidence") or "confirmed") if name else info.get("reason"),
                        info.get("branch"),
                        info.get("light"),
                        "frames",
                        info.get("observation_count"),
                        "score",
                        round(float(info["score"]), 3),
                        "gate",
                        round(float(info["threshold"]), 3),
                        flush=True,
                    )
                    detail = (
                        info.get("reason"),
                        float(info["score"]),
                        float(info["threshold"]),
                        info.get("branch"),
                        info.get("light"),
                        hints.get(subject.track_id),
                        info.get("evidence") if name else None,
                    )
                    found.append((sp, subject.track_id, name, box, _thumbnail(frame, box), detail))
                    decisions.append((sp, box, name, info.get("evidence")))
                if self.tracks:
                    self.tracks.identify(last, {sp}, decisions)
                with self.ready:
                    if not self.closed.is_set():
                        if last < self.cut_at:
                            continue
                        if found:
                            self.results[sp] = (last, time.monotonic(), found)
                        else:
                            self.results.pop(sp, None)
                        if sp == "cat" and not needs_neighbors(runner, subjects):
                            self.burst.clear()
                            self.next_sample = None
                        elif sp == "dog" and not found:
                            self.dog_sample_at = self.dog_sample = None
        except Exception as exc:
            if not self.closed.is_set():
                self._fail(exc)

    def run(self):
        if not self.profiles:
            self.status = "请先在档案中录入本机身份"
            return
        with LOCK:
            if self.closed.is_set():
                return
            runners = {}
            tasks = []
            try:
                import cv2

                cv2.setNumThreads(1)
                env = environment(self.folder, align_faces=self.align_faces)
                env.backends[KEYS["cat"]]["stop_requested"] = self.closed.is_set
                for sp, k in KEYS.items():
                    if self.closed.is_set():
                        return
                    if any(target == sp for target, _ in self.profiles):
                        runners[sp] = create_runner(env.backends[k])
                # Share the generic YOLO26s head. All NPU calls go through Detector's lock.
                gate = runners["dog"].body if "dog" in runners else runners["cat"].fallback_body
                pkg = observation_runtime(self.folder)
                if gate is None:
                    gate = Detector(_detectors(pkg.parent)["pets"], "detect")
                with zipfile.ZipFile(pkg) as archive:
                    options = json.loads(archive.read("petbot_edge/gate.json"))
                self.tracks = BoxTracks()
                worker = threading.Thread(target=self._detect, args=(gate, options), name="local-boxes")
                worker.start()
                tasks.append(worker)
                # One latest frame per species. Dog inference can exceed a cat track's history window.
                for sp, runner in runners.items():
                    task = threading.Thread(
                        target=self._recognize, args=(sp, runner), name="local-" + sp
                    )
                    task.start()
                    tasks.append(task)
                self.status = (
                    "正在对齐猫脸并识别…"
                    if self.align_faces and "cat" in runners
                    else "正在识别本机档案"
                )
                self.closed.wait()
            except Exception as exc:
                self._fail(exc)
            finally:
                self.stop()
                for task in tasks:
                    task.join()
                for runner in runners.values():
                    with suppress(Exception):
                        runner.close()
                release_memory()
