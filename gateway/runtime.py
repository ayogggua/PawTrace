# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-941650a179818872
"""Set the private filesystem boundary before importing any vision module."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# Review builds must not discover a neighbouring checkout or reuse live pairings.
LAB = Path(os.environ["PINEA_LAB"]).expanduser().resolve() if os.getenv("PINEA_LAB") else None
HOME = Path.home().resolve() / "Library/Application Support/PawTrace-Review"
GROUP = "spark_demo"
SPECIES = {"cat": "animal_identity", "dog": "dog_identity"}
OPTIONS = dict(
    pet_gate_enabled=True, yolo_box_tracking=True, identity_enabled=True, free_output_enabled=False
)


def private_dir(path):
    if path.is_symlink() or not path.resolve().is_relative_to(HOME.resolve()):
        raise ValueError("运行目录无效")
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


class Runtime:
    def __init__(self, space="demo", device="auto"):
        os.umask(0o077)
        sys.dont_write_bytecode = True
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", space):
            raise ValueError("实例名无效")
        if not LAB or not (LAB / "src/petbot_vision").is_dir() or not (LAB / "config/models.toml").is_file():
            raise SystemExit("完整推理需要单独授权的视觉运行库。请设置 PINEA_LAB，或使用 --help 查看命令。")
        if HOME.is_symlink() or HOME.resolve().is_relative_to(LAB):
            raise ValueError("运行根目录不可指向算法仓库")
        self.root = private_dir(private_dir(private_dir(HOME) / "spaces") / space)
        self.lock = (self.root / "gateway.lock").open("a")
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("该实例已在使用，请先停止网关或选择另一个实例。") from None
        self.owner = "pineacam:" + space
        self.data = private_dir(self.root / "data")
        self.inputs = private_dir(self.data / "input")
        self.logs = private_dir(self.data / "live_logs")
        profiles = private_dir(self.data / "pet_identity")
        # Do not inherit production routing, credentials or an old gallery.
        for key in list(os.environ):
            if key.startswith("PETBOT_"):
                del os.environ[key]
        os.environ.update(
            PETBOT_PROJECT_ROOT=str(self.root),
            PETBOT_IDENTITY_GALLERY_DIR=str(private_dir(profiles / "gallery")),
            PETBOT_DOG_IDENTITY_GALLERY_DIR=str(private_dir(profiles / "dog_gallery")),
            PETBOT_LIVE_SCOPE="identity",
            PETBOT_LIVE_CHANNELS="1",
            PETBOT_LIVE_MAX_ANALYSES="1",
            PETBOT_LIVE_IDLE_SECONDS="60",
            YOLO_CONFIG_DIR=str(private_dir(self.root / "yolo")),
            YOLO_OFFLINE="true",
            MPLCONFIGDIR=str(private_dir(self.root / "mpl")),
        )
        sys.path.insert(0, str(LAB / "src"))
        import onnxruntime

        onnxruntime.disable_telemetry_events()
        from petbot_vision.config import load_backends
        from petbot_vision.paths import get_project_root

        if get_project_root() != self.root:
            raise ValueError("运行根目录不匹配")
        self.revision = subprocess.check_output(
            ["git", "-C", LAB, "rev-parse", "HEAD"], text=True
        ).strip()
        models = LAB / "config/models.toml"
        all_models = load_backends(models, apply_deployment=False)
        self.backends = {
            k: all_models[k]
            for k in ("animal_detect", "animal_identity", "dog_identity", "pet_vlm_a", "pet_vlm_b")
        }
        for name in ("animal_detect", *SPECIES.values()):
            config = self.backends[name]
            for key in ("model", "body_model", "fallback_body_model", "face_model", "embedding_model"):
                if config.get(key):
                    path = (LAB / config[key]).resolve()
                    if not path.is_relative_to(LAB / ".cache/models"):
                        raise ValueError("模型位置不在本机只读权重目录")
                    config[key] = str(path)
            config.pop("embedding_model_url", None)
        for backend in ("pet_vlm_a", "pet_vlm_b"):
            config = self.backends[backend]
            config.update(
                prompt_config=str(LAB / config["prompt_config"]),
                pet_detector=self.backends["animal_detect"],
                pet_identity=self.backends["animal_identity"],
                dog_identity=self.backends["dog_identity"],
            )
        if device == "auto":
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.manifest = self.root / "sources.json"
        self.sources = json.loads(self.manifest.read_text()) if self.manifest.exists() else {}
        self.settings = {}
        private = self.root / "private.toml"
        if private.exists():
            if private.is_symlink() or not private.is_file() or private.stat().st_mode & 0o077:
                raise ValueError("实例配置 private.toml 仅限当前用户读取，请检查文件位置及权限")
            self.settings = tomllib.loads(private.read_text(encoding="utf-8"))
        save_json(
            self.root / "baseline.json",
            dict(
                commit=self.revision, config_sha256=digest(models), device=device, identity_group=GROUP
            ),
        )

    def register(self, name, file, credit, allow_private=False):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ValueError("素材标识无效")
        source = Path(file).expanduser().resolve(strict=True)
        if source.suffix.lower() not in {".mov", ".mp4", ".mkv", ".webm", ".ogv", ".avi"}:
            raise ValueError("仅支持本地视频")
        sha = digest(source)
        target = self.inputs / (sha + source.suffix.lower())
        if not target.exists():
            temp = target.with_suffix(".part")
            shutil.copyfile(source, temp)
            if digest(temp) != sha:
                raise ValueError("读取素材期间内容已变化")
            temp.replace(target)
        self.sources[name] = dict(
            file=target.name,
            sha256=sha,
            local=True,
            private_inference=allow_private,
            public=False,
            credit=credit,
        )
        save_json(self.manifest, self.sources)

    def source(self, name, remote=False):
        entry = self.sources.get(name)
        if not entry or not entry["local"] or (remote and not entry["private_inference"]):
            raise ValueError("未登记素材或授权范围不符")
        path = self.inputs / entry["file"]
        if path.is_symlink() or path.resolve().parent != self.inputs or digest(path) != entry["sha256"]:
            raise ValueError("素材完整性检查失败")
        return path

    def catalog(self):
        from petbot_vision.identity_archive import gallery_catalog

        return {
            species: [
                p
                for p in gallery_catalog(self.backends[key], species=species)["pets"]
                if p["group"] == GROUP
            ]
            for species, key in SPECIES.items()
        }

    def ready(self):
        from petbot_vision.runners.animal_identity import configuration_error

        return {sp: not configuration_error(self.backends[k]) for sp, k in SPECIES.items()}

    def doctor(self):
        import cv2
        import numpy as np
        from petbot_vision.config import analysis_defaults
        from petbot_vision.runners.factory import create_runner

        print("baseline", self.revision, self.device, self.root)
        print(
            "OpenCV",
            cv2.__version__,
            "FFmpeg",
            cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG),
            shutil.which("ffmpeg"),
            shutil.which("ffprobe"),
        )
        for key in ("animal_detect", *SPECIES.values()):
            cfg = self.backends[key]
            if (
                cfg.get("embedding_model_sha256")
                and digest(Path(cfg["embedding_model"])) != cfg["embedding_model_sha256"]
            ):
                raise ValueError("身份权重校验失败")
            runner = create_runner(cfg, self.device)
            try:
                runner.predict_at(np.full((480, 640, 3), 110, np.uint8), 1.0)
                print(key, "loaded", len(getattr(runner, "bank", {})))
            finally:
                runner.close()
        for key in ("pet_vlm_a", "pet_vlm_b"):
            print(key, "prompt_loaded", bool(analysis_defaults(self.backends[key])["system_prompt"]))
        for sp, profiles in self.catalog().items():
            print(sp, [(p["name"], p["total_samples"]) for p in profiles])

    def archive(self, args):
        import time

        from petbot_vision.identity_archive import IdentityArchiveManager

        manager = IdentityArchiveManager(self.root, self.backends, self.source)
        try:
            if args.command == "enroll":
                job = manager.start(
                    self.owner, args.source, GROUP, args.name, self.device, species=args.species
                )
                while job["status"] in {"queued", "running", "stopping"}:
                    time.sleep(0.25)
                    job = manager.status(self.owner, job["id"])
            else:
                job = manager.resolve(self.owner, args.job, args.decision, args.action, args.name)
            print(job["id"], job["status"], job["message"])
            for row in job["results"]:
                print(
                    {k: row[k] for k in ("status", "name", "decision_id", "match_reason") if k in row}
                )
        finally:
            manager.close()
