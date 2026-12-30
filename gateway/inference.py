# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-bc5bedfb177e6aa8
"""Explicit model selection. Never route failed inference to another provider."""

import copy
import http.client
import json
import secrets
import socket
import ssl
import subprocess
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import certifi

from .runtime import GROUP, HOME, OPTIONS, digest

LOCAL_MODEL = "minicpm-v-4.7-1b-q8_0"
WEIGHTS = {
    "MiniCPM-V-4_7-1B-Q8_0.gguf": "32322779352e9c6e7b9748ecbf62c9b8a6570bb8630fa4dddb9d0394528ea7fa",
    "mmproj-model-f16.gguf": "fb9cc047a3cdad5317fd8433a4aeda2d22f00f02ca4bd93b34ad84165b25a900",
}


def local_schema(env, config):
    """Express the existing decoder's species/parent constraints at generation time."""
    from petbot_vision.runners.gemini_live import EMOTION_DETAIL_PARENTS

    def inline(value):
        if isinstance(value, dict):
            return "{" + ", ".join(f"{k} = {inline(v)}" for k, v in value.items()) + "}"
        if isinstance(value, list):
            return "[" + ", ".join(map(inline, value)) + "]"
        return json.dumps(value, ensure_ascii=False)

    source = tomllib.loads(Path(config["prompt_config"]).read_text())
    schema = source["response_schema"]
    subjects = schema["properties"]["subjects"]
    item = subjects["items"]
    alternatives = []
    for species in item["properties"]["category"]["enum"]:
        groups = {}
        for label in item["properties"]["emotion"]["enum"]:
            details = tuple(
                d
                for d in item["properties"]["emotion_detail"]["enum"]
                if d == "unknown" or (species == "cat" and EMOTION_DETAIL_PARENTS.get(d) == label)
            )
            groups.setdefault(details, []).append(label)
        for details, parents in groups.items():
            branch = copy.deepcopy(item)
            props = branch["properties"]
            props["category"]["enum"] = [species]
            props["emotion"]["enum"] = parents
            props["emotion_detail"]["enum"] = list(details)
            alternatives.append(branch)
    subjects["items"] = {"oneOf": alternatives}
    local = env.root / "local-model.toml"
    # This project only enables fixed-label inference on the local 1B runner.
    local.write_text(
        "\n".join(
            f"{key} = {inline(source[key])}"
            for key in ("profile", "system_prompt", "request_prompt", "response_schema")
        )
    )
    config["prompt_config"] = str(local)


class Model:
    def __init__(self, runtime, mode):
        self.runtime = runtime
        self.mode = mode
        self.proc = None
        self.keyfile = runtime.root / "model.token"
        self.backend = "pet_vlm_b" if mode == "private" else "pet_vlm_a"
        self.config = runtime.backends[self.backend]
        self.ready = False
        self.reason = "IDENTITY_ONLY"

    def open(self, *, scene_only=False):
        if self.mode == "identity":
            return
        if self.mode == "private":
            cfg = self.runtime.settings.get("minicpm", {})
            addr = urlsplit(cfg.get("endpoint", ""))
            if (
                addr.scheme != "https"
                or not addr.hostname
                or addr.username
                or addr.password
                or addr.query
                or addr.fragment
                or addr.path.rstrip("/") != "/v1"
                or not cfg.get("token")
            ):
                raise ValueError("私有节点需要显式配置 HTTPS /v1 和凭证")
            self.config.update(endpoint=cfg["endpoint"].rstrip("/"), token=cfg["token"])
        else:
            if scene_only:
                self.config = {}
            else:
                local_schema(self.runtime, self.config)
            weights = [HOME / "models" / name for name in WEIGHTS]
            binary = HOME / "bin/llama-b13304/llama-server"
            if not binary.is_file() or not all(p.is_file() for p in weights):
                self.reason = "MISSING_LOCAL_MODEL"
                return
            if not all(digest(p) == WEIGHTS[p.name] for p in weights):
                raise ValueError("本机模型文件校验失败")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            token = secrets.token_urlsafe(32)
            self.keyfile.write_text(token + "\n")
            self.config.update(endpoint=f"http://127.0.0.1:{port}/v1", token=token, model=LOCAL_MODEL)
            self.proc = subprocess.Popen(
                [
                    binary,
                    "-m",
                    *weights[:1],
                    "--mmproj",
                    weights[1],
                    "--alias",
                    LOCAL_MODEL,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "-c",
                    "16384",
                    "-np",
                    "1",
                    "--api-key-file",
                    self.keyfile,
                    "--no-webui",
                    "--reasoning",
                    "off",
                    "--log-disable",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 45
            while self.proc.poll() is None and time.monotonic() < deadline:
                if self.probe():
                    break
                time.sleep(0.3)
            self.keyfile.unlink(missing_ok=True)
        self.probe()

    def probe(self):
        if self.mode == "identity" or not self.config.get("endpoint"):
            return False
        self.ready = False
        self.reason = "MODEL_OFFLINE"
        if self.mode == "local" and (self.proc is None or self.proc.poll() is not None):
            return False
        target = urlsplit(self.config["endpoint"])
        conn = (
            http.client.HTTPSConnection(
                target.hostname,
                target.port,
                timeout=4,
                context=ssl.create_default_context(cafile=certifi.where()),
            )
            if target.scheme == "https"
            else http.client.HTTPConnection("127.0.0.1", target.port, timeout=2)
        )
        try:
            conn.request(
                "GET", "/v1/models", headers={"Authorization": "Bearer " + self.config["token"]}
            )
            response = conn.getresponse()
            if response.status != 200:
                self.reason = "MODEL_AUTH" if response.status in (401, 403) else "MODEL_UNAVAILABLE"
                return False
            models = json.loads(response.read(262144))["data"]
            self.ready = any(m["id"] == self.config["model"] for m in models)
            self.reason = None if self.ready else "MODEL_MISMATCH"
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            pass
        finally:
            conn.close()
        return self.ready

    def analysis(self):
        from petbot_vision.config import with_analysis_options, with_identity_group
        from petbot_vision.runners.remote_pet_vlm import configuration_error

        if not self.probe():
            return None
        cfg = with_identity_group(with_analysis_options(self.config, OPTIONS), GROUP)
        if configuration_error(cfg):
            self.ready = False
            self.reason = "MODEL_CONFIG"
            return None
        return dict(
            backend=self.backend,
            sample_fps=1.0,
            device=self.runtime.device,
            record_analysis=True,
            identity_group=GROUP,
            analysis_options=OPTIONS,
        )

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.keyfile.unlink(missing_ok=True)
