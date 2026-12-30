# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-8066e22d9c64244c
"""Private scene gateway for a paired board. No camera listener, gallery or persistent media."""

import argparse
import asyncio
import hmac
import http.client
import json
import re
import ssl
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import observation
from .description import caption

MODEL = "minicpm-v-4.7-35b-a3b-int4"
LIMIT = 512 * 1024


def private_text(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("凭证仅限服务用户读取")
    return path.read_text().strip()


def model_endpoint(endpoint):
    target = urlsplit(endpoint)
    local = target.scheme == "http" and target.hostname == "127.0.0.1" and target.port is not None
    if (
        (target.scheme != "https" and not local)
        or not target.hostname
        or target.username is not None
        or target.password is not None
        or target.port == 0
        or target.query
        or target.fragment
        or target.path.rstrip("/") != "/v1"
    ):
        raise ValueError("模型地址须为 HTTPS /v1，只有显式指定端口的本机回环地址可用 HTTP")
    return target


def model_connection(config, timeout):
    target = model_endpoint(config["endpoint"])
    if target.scheme == "http":
        return http.client.HTTPConnection(target.hostname, target.port, timeout=timeout)
    return http.client.HTTPSConnection(
        target.hostname,
        target.port,
        timeout=timeout,
        context=ssl.create_default_context(cafile=certifi.where()),
    )


def private_model(config, jpeg):
    return caption(model_connection(config, 14), config["token"], MODEL, jpeg)


def create_app(config_file, device_token, *, local_model=None, ingress_host=None, feature_root=None):
    if local_model is None:
        config = tomllib.loads(private_text(config_file)).get("minicpm", {})
        if not isinstance(config, dict) or not all(
            isinstance(config.get(k), str) and config[k].strip() for k in ("endpoint", "token")
        ):
            raise ValueError("请在仓库外的 private.toml 填写 MiniCPM 地址和令牌")
        model_endpoint(config["endpoint"])
        model_name = MODEL
        infer = private_model

        def recognize(window):
            template = json.loads(private_text(config_file.with_name("observation.json")))
            return observation.observe(model_connection(config, 45), config, MODEL, template, window)
    else:
        from .inference import LOCAL_MODEL
        from .scene import describe_jpeg, observe_local

        if (
            config_file is not None
            or ingress_host
            or not local_model.ready
            or local_model.mode != "local"
        ):
            raise ValueError("Mac 模式仅允许就绪的本地模型")
        model_name = LOCAL_MODEL
        config = local_model.config
        infer = describe_jpeg

        def recognize(window):
            return observe_local(config, window)

    if not config.get("token") or not config.get("endpoint"):
        raise ValueError("模型服务未配置")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    if ingress_host:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=[ingress_host], www_redirect=False)
    busy = asyncio.Lock()
    next_allowed = 0.0

    def check(req):
        try:
            key = private_text(device_token)
        except (OSError, ValueError):
            key = ""
        auth = req.headers.get("authorization", "").encode()
        if (
            not 32 <= len(key) <= 128
            or key == config["token"]
            or req.headers.get("origin")
            or not hmac.compare_digest(auth, ("Bearer " + key).encode())
        ):
            raise HTTPException(401)

    @app.get("/api/device/pairing")
    async def health(request: Request):
        check(request)
        return {"service": "pineacam-scene", "model": model_name, "v2_features": feature_root is not None}

    if feature_root is not None:
        from . import features

        if not (feature_root / "vision-cpu.zip").is_file():
            raise ValueError("缺少辅助建档组件")

        @app.post("/api/device/v2-features")
        async def v2_features(request: Request):
            nonlocal next_allowed
            check(request)
            if busy.locked() or time.monotonic() < next_allowed:
                raise HTTPException(429)
            async with busy:
                next_allowed = time.monotonic() + 1.9
                data = await features.respond(request, feature_root)
                return JSONResponse(data, headers={"Cache-Control": "no-store"})

    @app.post("/api/device/scene-frame")
    @app.post("/api/device/pet-observation")
    async def describe(request: Request):
        nonlocal next_allowed
        check(request)
        pets = request.url.path.endswith("/pet-observation")
        content_type = "application/octet-stream" if pets else "image/jpeg"
        if request.headers.get("content-type") != content_type:
            raise HTTPException(415)
        size = request.headers.get("content-length", "")
        if (
            not size.isascii()
            or not size.isdigit()
            or len(size) > 7
            or not 4 <= int(size) <= (observation.LIMIT if pets else LIMIT)
            or "transfer-encoding" in request.headers
        ):
            raise HTTPException(413)
        if busy.locked() or time.monotonic() < next_allowed:
            raise HTTPException(429)
        async with busy:
            try:
                body = await asyncio.wait_for(request.body(), timeout=6)
            except TimeoutError:
                raise HTTPException(408) from None
            if len(body) != int(size):
                raise HTTPException(400)
            if pets:
                try:
                    window = observation.unpack(body)
                except (ValueError, RecursionError):
                    raise HTTPException(400) from None
            elif not body.startswith(b"\xff\xd8\xff") or not body.endswith(b"\xff\xd9"):
                raise HTTPException(400)
            next_allowed = time.monotonic() + 1.9
            try:
                if pets:
                    data = await asyncio.to_thread(recognize, window)
                    return JSONResponse(data, headers={"Cache-Control": "no-store"})
                result = await asyncio.to_thread(infer, config, body)
            except (
                OSError,
                http.client.HTTPException,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
            ):
                raise HTTPException(502, "模型暂不可用") from None
            return {"text": result, "model": model_name}

    return app


def main():
    p = argparse.ArgumentParser(prog="python -m gateway.relay")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--device-token", type=Path, required=True)
    p.add_argument("--feature-root", type=Path, help="启用独立 V2 建档组件的私有模型目录")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18883)
    p.add_argument("--cert")
    p.add_argument("--key")
    p.add_argument("--ingress-host", help="本机 HTTPS 反向代理传入的网关域名")
    args = p.parse_args()
    if args.ingress_host and (
        args.cert
        or args.key
        or args.host != "127.0.0.1"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9]", args.ingress_host)
    ):
        p.error("反向代理模式应监听回环地址，并配置有效的网关域名")
    if bool(args.cert) != bool(args.key) or (args.host != "127.0.0.1" and not args.cert):
        p.error("非本机监听必须配置 HTTPS")
    uvicorn.run(
        create_app(args.config, args.device_token, ingress_host=args.ingress_host,
                   feature_root=args.feature_root),
        host=args.host,
        port=args.port,
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
        access_log=False,
        proxy_headers=False,
        server_header=False,
        limit_concurrency=8,
        timeout_keep_alive=4,
        headers=[("cache-control", "no-store")],
    )


if __name__ == "__main__":
    main()
