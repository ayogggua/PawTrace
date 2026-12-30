# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-0871381d6ee2f4bf
"""Stateless, paired hardware request for a single time-ordered MiniCPM window."""

import base64
import json
import re
from types import SimpleNamespace

FRAME_LIMIT = 512 * 1024
LIMIT = 256 + 4 * (FRAME_LIMIT + 4)
FIELDS = (
    "category",
    "bbox_yxyx",
    "behavior",
    "evidence",
    "emotion",
    "emotion_detail",
    "emotion_evidence",
)


def template(prompt_path, model):
    # Export on the private build machine. The relay needs neither the lab nor its gallery.
    from petbot_vision.runners.remote_pet_vlm import (
        RemotePetVLMRunner,
        _json_schema,
        load_prompt_config,
    )

    options = load_prompt_config({"prompt_config": str(prompt_path)})
    agent = SimpleNamespace(
        model=model,
        options=options,
        schema=_json_schema(options["response_schema"]),
        _free_output=False,
    )
    request = RemotePetVLMRunner._payload(agent, [])
    if len(request["messages"][1]["content"]) != 2:
        raise ValueError("请检查平台观察模板")
    return request


def unpack(packet):
    header, sep, body = packet.partition(b"\n")
    if not sep or len(header) > 255:
        raise ValueError("采样头无效")
    meta = json.loads(header)
    if not isinstance(meta, dict) or set(meta) != {"nonce", "ages_ms"}:
        raise ValueError("采样字段无效")
    nonce, ages = meta["nonce"], meta["ages_ms"]
    if not isinstance(nonce, str) or not re.fullmatch("[a-f0-9]{32}", nonce):
        raise ValueError("采样编号无效")
    if (
        not isinstance(ages, list)
        or not 1 <= len(ages) <= 4
        or ages[-1] != 0
        or any(type(x) is not int or not 0 <= x <= 6000 for x in ages)
        or ages != sorted(set(ages), reverse=True)
    ):
        raise ValueError("采样时序无效")
    frames = []
    offset = 0
    for age in ages:
        size = int.from_bytes(body[offset : offset + 4], "big")
        offset += 4
        jpg = body[offset : offset + size]
        if (
            not 4 <= size <= FRAME_LIMIT
            or len(jpg) != size
            or not jpg.startswith(b"\xff\xd8\xff")
            or not jpg.endswith(b"\xff\xd9")
        ):
            raise ValueError("采样帧无效")
        frames.append((age, jpg))
        offset += size
    if offset != len(body):
        raise ValueError("多余数据")
    return nonce, frames


def observe(client, config, model, payload, window):
    # payload is fresh for each request. Only supply the images and relative times to MiniCPM.
    if payload["model"] != model:
        raise ValueError("观察模板与模型不匹配")
    nonce, frames = window
    parts = []
    for age, jpeg in frames:
        label = (
            f"历史参考画面（{age / 1000:.1f} 秒前）：" if age else "当前画面，目标与位置以此图为准："
        )
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        parts.extend(
            [{"type": "text", "text": label}, {"type": "image_url", "image_url": {"url": url}}]
        )
    payload["messages"][1]["content"][1:1] = parts
    # Behavior-specific instructions come from the separately supplied template.
    try:
        client.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload, ensure_ascii=False).encode(),
            {"Authorization": "Bearer " + config["token"], "Content-Type": "application/json"},
        )
        with client.getresponse() as response:
            if response.status != 200:
                raise OSError("推理请求失败")
            result = json.loads(response.read(65536))
    finally:
        client.close()
    choice = result["choices"][0]
    if result["model"] != model or choice["finish_reason"] != "stop":
        raise ValueError("模型或结束状态无效")
    content = re.sub(r"^\s*<think>.*?</think>", "", choice["message"]["content"], flags=re.S)
    subjects = json.loads(content)["subjects"]
    if not isinstance(subjects, list) or len(subjects) > 4:
        raise ValueError("目标数无效")
    # Never pass model-provided identity tags, IDs or tracks across this boundary.
    data = {"subjects": [{key: item[key] for key in FIELDS} for item in subjects]}
    return {"nonce": nonce, "model": model, "data": data}
