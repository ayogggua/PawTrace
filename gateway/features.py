# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-4c3bfe9b9b6b3f3d
"""Isolated V2 feature extraction for paired cameras. The helper has no gallery or credentials."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from fastapi import HTTPException

from device.v2_features import MAX_BYTES, REPLY_LIMIT

HEADS = {
    "body": (
        "04e3db0725d22d6b0589753c1d21fe596cdc1c4e04079f1a7672efa224155d20",
        "f4a59f96c3ede9002ed33f356da909db5a8fefe84fb63c6dd1ebda89b63a3db2",
    ),
    "face": (
        "fa69a78d2550f612d0dd08fdf013c882f963040a163ca1e3afc87145803a2a6c",
        "7213a01635b4b6627130e817dfd7f29ea45da987fc8b342f0196badb65b8950a",
    ),
    "pets": (
        "eb2dd34426c48a34136e602dacefd681a8876a6514b01f3ca1dbd02bbe82ae98",
        "02075d96f6bf06d061f9329b4775dc7c3bb5ac140c77bc5c0e465d305c46d6c1",
    ),
}


def run(build, packet):
    """Clean up the working directory in the parent even when the worker times out."""
    if not 1 <= len(packet) <= MAX_BYTES:
        raise ValueError("采集数据大小无效")
    if not (build / "vision-cpu.zip").is_file():
        raise OSError("未安装 V2 辅助建档组件")
    with tempfile.TemporaryDirectory(prefix="paw-v2-") as folder:
        work = Path(folder).resolve()
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "gateway.features", str(build.resolve()), str(work)],
            cwd=Path(__file__).resolve().parents[1],
            env={
                "HOME": str(work),
                "TMPDIR": str(work),
                "PATH": os.defpath,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "2",
                "PYTHONUTF8": "1",
            },
            input=packet,
            capture_output=True,
            timeout=26,
            check=False,
        )
        if proc.returncode == 2:
            raise ValueError("建档请求无效")
        if proc.returncode or not 0 < len(proc.stdout) <= REPLY_LIMIT:
            raise OSError("建档任务未完成")
        return json.loads(proc.stdout)


async def respond(request, build):
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415)
    size = request.headers.get("content-length", "")
    if (
        "transfer-encoding" in request.headers
        or not size.isascii()
        or not size.isdigit()
        or len(size) > 7
        or not 1 <= int(size) <= MAX_BYTES
    ):
        raise HTTPException(413)
    try:
        payload = await asyncio.wait_for(request.body(), timeout=8)
        if len(payload) != int(size):
            raise HTTPException(400)
        return await asyncio.to_thread(run, build, payload)
    except (TimeoutError, subprocess.TimeoutExpired):
        raise HTTPException(504) from None
    except ValueError:
        raise HTTPException(400) from None
    except OSError:
        raise HTTPException(503) from None


def host_environment(build, work, aligned=False):
    """Import the private CPU adapter only in an isolated enrollment process."""
    package = build / "vision-cpu.zip"
    if package.is_symlink() or package.stat().st_mode & 0o077:
        raise OSError("建档组件权限异常")
    sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "device"), str(package)]
    import cv2
    import edge
    import onnxruntime

    cv2.setNumThreads(1)
    onnxruntime.disable_telemetry_events()
    heads = {}
    for name, (weight_sha, label_sha) in HEADS.items():
        model = build / "models" / f"{name}.onnx"
        edge._verify(model, weight_sha)
        edge._verify(build / "npu" / f"{name}.json", label_sha)
        heads[name] = str(model)
    with zipfile.ZipFile(package) as bundle:
        config = json.loads(bundle.read("petbot_edge/identity.json"))
    return edge.configure(build, work, config, heads, aligned)


def extract(build, work, payload):
    env = host_environment(build, work)
    import cv2
    import numpy as np
    from petbot_edge.identity_archive import IdentityArchiveManager

    from device.v2_features import pack, unpack

    cfg = env.backends["cat_identity_v2"]
    meta, frames = unpack(payload, cfg)
    cfg["align_faces"] = meta["aligned"]
    path = work / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 1, (640, 480))
    try:
        if not writer.isOpened():
            raise OSError("建档视频不可用")
        for jpg in frames:
            frame = cv2.imdecode(
                np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if frame is None or frame.shape != (480, 640, 3):
                raise ValueError("采集帧不可用")
            writer.write(frame)
    finally:
        writer.release()
    manager = IdentityArchiveManager(work, env.backends, lambda _: path)
    try:
        job = manager.start(
            env.owner, path.name, "local", "sample", "cpu", species="cat_v2", light=meta["light"]
        )
        while job["status"] in {"running", "queued"}:
            time.sleep(0.04)
            job = manager.status(env.owner, job["id"])
    finally:
        manager.close()
    if job["status"] != "completed":
        message = job.get("message", "")
        if "多只猫" in message or "多段" in message:
            return {"meta": meta, "status": "ambiguous"}
        if "清晰" in message:
            return {"meta": meta, "status": "insufficient"}
        raise OSError("无法提取建档特征")
    (item,) = job["results"]
    if item["status"] != "created" or item["pet_id"] != "local/sample":
        raise OSError("建档目标异常")
    return pack(Path(cfg["gallery_dir"]) / "local/sample", meta, item["valid_frames"])


if __name__ == "__main__":
    os.umask(0o077)
    try:
        response = extract(Path(sys.argv[1]), Path(sys.argv[2]), sys.stdin.buffer.read(MAX_BYTES + 1))
        print(json.dumps(response, allow_nan=False, separators=(",", ":")))
    except (ValueError, RecursionError):
        sys.exit(2)
