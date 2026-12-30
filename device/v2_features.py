# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-93eba526e755e726
"""Bounded interchange for a single, unnamed V2 enrollment. No remote paths or files."""

import base64
import hashlib
import json
import math
import re
import secrets

MAX_BYTES = 10 * (512 * 1024 + 4) + 512
REPLY_LIMIT = 96 * 1024
ROUTE = "v2-features"


def signature(config):
    from edge import V2_FORMAT

    version = json.dumps([V2_FORMAT, config["model_files"]], sort_keys=True).encode()
    return hashlib.sha256(version).hexdigest()


def request(config, frames, light):
    from edge import V2_FORMAT

    aligned = config["align_faces"]
    if len(frames) != (10 if aligned else 6) or light not in ("auto", "day", "night"):
        raise ValueError("建档画面数量或光照无效")
    meta = {
        "format": V2_FORMAT,
        "version": signature(config),
        "aligned": aligned,
        "light": light,
        "nonce": secrets.token_hex(16),
    }
    payload = (
        json.dumps(meta).encode()
        + b"\n"
        + b"".join(len(frame).to_bytes(4, "big") + frame for frame in frames)
    )
    return meta, payload


def unpack(payload, config):
    from edge import V2_FORMAT
    from enrollment import check_frame

    header, sep, raw = payload.partition(b"\n")
    if not sep or len(header) > 511 or len(payload) > MAX_BYTES:
        raise ValueError("采集数据无效")
    meta = json.loads(header)
    if (
        not isinstance(meta, dict)
        or set(meta) != {"format", "version", "aligned", "light", "nonce"}
        or meta["format"] != V2_FORMAT
        or meta["version"] != signature(config)
        or not isinstance(meta["nonce"], str)
        or not re.fullmatch("[0-9a-f]{32}", meta["nonce"])
        or type(meta["aligned"]) is not bool
        or meta["light"] not in ("auto", "day", "night")
    ):
        raise ValueError("建档参数不匹配")
    frames, offset = [], 0
    for _ in range(10 if meta["aligned"] else 6):
        size = int.from_bytes(raw[offset : offset + 4], "big")
        offset += 4
        jpg = raw[offset : offset + size]
        if len(jpg) != size:
            raise ValueError("采集帧不完整")
        check_frame(jpg)
        frames.append(jpg)
        offset += size
    if offset != len(raw):
        raise ValueError("多余的采集数据")
    return meta, frames


def pack(directory, meta, valid):
    import numpy as np

    samples = {}
    for part in ("face", "bodies"):
        rows = samples[part] = []
        path = directory / part
        if path.is_dir():
            vectors = np.load(path / "samples.npy", allow_pickle=False)
            tags = json.loads((path / "metadata.json").read_text())
            for vec, tag in zip(vectors, tags, strict=True):
                encoded = base64.b64encode(vec.astype("<f4").tobytes()).decode("ascii")
                rows.append(dict(feature=encoded, **tag))
    return {"meta": meta, "status": "ready", "valid": valid, "samples": samples}


def validate(reply, expected):
    import numpy as np

    if (
        not isinstance(reply, dict)
        or reply.get("meta") != expected
        or type(reply["meta"]["aligned"]) is not bool
    ):
        raise ValueError("辅助建档版本或请求不一致")
    if reply.get("status") in ("ambiguous", "insufficient"):
        return None
    samples, valid = reply["samples"], reply["valid"]
    count = 10 if expected["aligned"] else 6
    if (
        reply.get("status") != "ready"
        or type(valid) is not int
        or not 2 <= valid <= count
        or not isinstance(samples, dict)
        or set(samples) != {"face", "bodies"}
    ):
        raise ValueError("建档结果无效")
    times = set()
    for part, dim in (("face", 384), ("bodies", 512)):
        rows = samples[part]
        if not isinstance(rows, list) or len(rows) > valid:
            raise ValueError("建档样本数异常")
        seen = set()
        for row in rows:
            if set(row) != {"feature", "time", "bbox", "light", "breed", "quality"}:
                raise ValueError("建档字段无效")
            t, light, box, breed = row["time"], row["light"], row["bbox"], row["breed"]
            if (
                type(t) not in (int, float)
                or t not in range(count)
                or t in seen
                or light not in ("day", "night")
                or expected["light"] not in ("auto", light)
                or type(row["quality"]) not in (float, int)
                or not 0 <= row["quality"] <= 1
                or not isinstance(box, list)
                or len(box) != 4
                or not all(type(x) in (int, float) and math.isfinite(x) for x in box)
                or not (0 <= box[0] < box[2] <= 640 and 0 <= box[1] < box[3] <= 480)
                or min(int(box[2]) - int(box[0]), int(box[3]) - int(box[1])) < 2
                or (breed is not None and not re.fullmatch(r"[\w -]{1,64}", breed))
            ):
                raise ValueError("建档样本参数无效")
            raw = base64.b64decode(row["feature"], validate=True)
            vec = np.frombuffer(raw, dtype="<f4")
            if (
                len(vec) != dim
                or not np.isfinite(vec).all()
                or not 0.999 <= np.linalg.norm(vec) <= 1.001
            ):
                raise ValueError("建档特征无效")
            row["feature"] = vec
            seen.add(t)
            times.add(t)
    if not 1 <= len(times) <= valid:
        raise ValueError("有效帧数异常")
    return samples


def thumbnail(frames, samples):
    """Review the local crop only. Nothing returned by a helper is decoded as a picture."""
    import cv2
    import numpy as np

    rows = samples["face"] or samples["bodies"]
    best = max(rows, key=lambda r: r["quality"])
    frame = cv2.imdecode(
        np.frombuffer(frames[int(best["time"])], np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    x, y, right, bottom = map(int, best["bbox"])
    crop = frame[y:bottom, x:right]
    scale = min(1.0, 320 / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", crop)[1].tobytes()
