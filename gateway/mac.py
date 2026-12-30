# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-aabea7611e084cac
"""A paired LAN camera for the existing Mac-only MiniCPM and identity pipeline."""

import argparse
import asyncio
import hashlib
import http.client
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException, Request, Response

from device.enrollment import (
    CLIP_LIMIT,
    FRAME_LIMIT,
    InvalidCapture,
    check_frame,
    enroll_clip,
)
from device.stream import CameraStream

from . import features, observation
from .runtime import GROUP, HOME, SPECIES, Runtime, save_json

PORT = 18883


def credentials(root, name):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    cert, key, token = (root / n for n in ("mac.pem", "mac.key", "mac.token"))
    if not any(p.exists() for p in (cert, key, token)):
        secret = ec.generate_private_key(ec.SECP256R1())
        now = datetime.now(UTC)
        cn = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        signed = (
            x509.CertificateBuilder()
            .subject_name(cn)
            .issuer_name(cn)
            .public_key(secret.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .sign(secret, hashes.SHA256())
        )
        key.write_bytes(
            secret.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        cert.write_bytes(signed.public_bytes(serialization.Encoding.PEM))
        token.write_text(secrets.token_urlsafe(32))
    if any(p.is_symlink() or not p.is_file() or p.stat().st_mode & 0o077 for p in (key, token, cert)):
        raise ValueError("请检查 Mac 配对文件和权限")
    signed = x509.load_pem_x509_certificate(cert.read_bytes())
    if name not in signed.extensions.get_extension_for_class(
        x509.SubjectAlternativeName
    ).value.get_values_for_type(x509.DNSName) or signed.not_valid_after_utc <= datetime.now(UTC):
        raise ValueError("Mac 名称已变更或证书已过期，请重新配对")
    save_json(
        root / "access.json",
        dict(sha256=hashlib.sha256(token.read_bytes()).hexdigest(), expires=time.time() + 86400),
    )
    return str(cert), str(key)


def enroll(env, records, packet, replace_id=None):
    from petbot_vision.identity_archive import IdentityArchiveManager

    try:
        if replace_id is not None:
            header = json.loads(packet.split(b"\n", 1)[0])
            target = records.by_alias.get(replace_id)
            if not target or target != (header["species"], f"{GROUP}/{header['name']}"):
                raise HTTPException(409)
        outcome = enroll_clip(
            env,
            packet,
            IdentityArchiveManager,
            GROUP,
            SPECIES,
            replace=replace_id is not None,
            review=replace_id is not None,
        )
    except (InvalidCapture, json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        raise HTTPException(400) from None
    if outcome["status"] == "created":
        records.refresh()
        outcome["pet_id"] = records.by_id[outcome.pop("key")]["pet_id"]
    return outcome


class Receiver:
    limits = {
        "/api/device/frame": FRAME_LIMIT,
        "/api/device/enroll": CLIP_LIMIT,
        "/api/device/v2-features": features.MAX_BYTES,
        "/api/device/pet-observation": observation.LIMIT,
    }

    def __init__(self, name, stream):
        self.name = name
        self.stream = stream
        self.lock = threading.Lock()
        self.pending = None
        self.feature_root = HOME / "edge-build"

    @property
    def has_features(self):
        return (self.feature_root / "vision-cpu.zip").is_file()

    def expire(self, ticket):
        with self.lock:
            if self.pending and self.pending[0] == ticket:
                self.pending[2].discard()
                self.pending = None

    def stage(self, env, records, packet, replace_id):
        if self.pending:
            raise HTTPException(409)
        result = enroll(env, records, packet, replace_id)
        if result["status"] == "ready":
            ticket = secrets.token_hex(24)
            self.pending = (ticket, replace_id, result.pop("proposal"))
            result["ticket"] = ticket
            timer = threading.Timer(300, self.expire, args=(ticket,))
            timer.daemon = True
            timer.start()
        return result

    def decide(self, records, ticket, decision):
        if not self.pending or ticket != self.pending[0] or decision not in ("confirm", "cancel"):
            raise HTTPException(409)
        _, alias, proposal = self.pending
        self.pending = None
        try:
            if decision == "cancel":
                return {"status": "cancelled"}
            if records.by_alias.get(alias) != proposal.key:
                raise HTTPException(409)
            proposal.confirm()
            records.refresh()
            return {"status": "created", "pet_id": alias}
        finally:
            proposal.discard()

    def start(self, session, request_id, scene):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("BUSY")
        try:
            return session.start(request_id, scene=scene)
        finally:
            self.lock.release()

    def attach(self, api, session, records):
        if session.model.mode != "local" or session.is_file:
            raise ValueError("仅支持 Mac 本地相机服务")

        @api.post("/frame")
        async def receive(request: Request):
            sid = request.headers.get("x-session-id")
            if not sid or sid != session.sid or session.stopping.is_set():
                raise HTTPException(409)
            if request.headers.get("content-type") != "image/jpeg":
                raise HTTPException(415)
            body = await asyncio.wait_for(request.body(), timeout=3)
            try:
                check_frame(body)
            except InvalidCapture:
                raise HTTPException(400) from None
            if session.sid != sid or session.stopping.is_set():
                raise HTTPException(409)
            self.stream.publish_jpeg(body)
            return Response(status_code=204)

        @api.post("/pet-observation")
        async def pet_observation(request: Request):
            from .scene import observe_local

            if request.headers.get("content-type") != "application/octet-stream":
                raise HTTPException(415)
            if session.sid or not session.model.ready or not self.lock.acquire(blocking=False):
                raise HTTPException(409)
            try:
                try:
                    window = observation.unpack(await asyncio.wait_for(request.body(), timeout=6))
                except (ValueError, RecursionError, TimeoutError):
                    raise HTTPException(400) from None
                try:
                    return await asyncio.to_thread(observe_local, session.model.config, window)
                except (
                    OSError,
                    http.client.HTTPException,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                ):
                    raise HTTPException(502, "本地模型暂不可用") from None
            finally:
                self.lock.release()

        @api.post("/v2-features")
        async def v2_features(request: Request):
            if not self.has_features:
                raise HTTPException(503)
            if session.sid or self.pending or not self.lock.acquire(blocking=False):
                raise HTTPException(409)
            try:
                if session.sid or self.pending:
                    raise HTTPException(409)
                return await features.respond(request, self.feature_root)
            finally:
                self.lock.release()

        @api.post("/enroll")
        async def capture(request: Request):
            if request.headers.get("content-type") != "application/octet-stream":
                raise HTTPException(415)
            if session.sid or not self.lock.acquire(blocking=False):
                raise HTTPException(409)
            try:
                if session.sid:
                    raise HTTPException(409)
                data = await asyncio.wait_for(request.body(), timeout=25)
                return await asyncio.to_thread(
                    self.stage, session.runtime, records, data, request.query_params.get("replace_id")
                )
            finally:
                self.lock.release()

        @api.post("/enrollment")
        async def enrollment(request: Request):
            try:
                data = await asyncio.wait_for(request.json(), timeout=5)
                ticket, decision = data["ticket"], data["decision"]
            except (KeyError, ValueError, TypeError):
                raise HTTPException(400) from None
            if session.sid or not self.lock.acquire(blocking=False):
                raise HTTPException(409)
            try:
                if session.sid:
                    raise HTTPException(409)
                return await asyncio.to_thread(self.decide, records, ticket, decision)
            finally:
                self.lock.release()


def main():
    from .api import serve

    os.umask(0o077)
    p = argparse.ArgumentParser(prog="python -m gateway.mac")
    p.add_argument("--space", default="mac")
    p.add_argument("--interface", default="en0")
    args = p.parse_args()
    if not re.fullmatch(r"en\d{1,3}", args.interface):
        p.error("需要本机网络接口")
    address = subprocess.check_output(
        ["/usr/sbin/ipconfig", "getifaddr", args.interface], text=True
    ).strip()
    ip = ipaddress.IPv4Address(address)
    if not any(
        ip in ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ):
        p.error("请连接私人局域网")
    name = (
        subprocess.check_output(["/usr/sbin/scutil", "--get", "LocalHostName"], text=True)
        .strip()
        .lower()
        + ".local"
    )
    if ip not in {
        ipaddress.ip_address(r[4][0]) for r in socket.getaddrinfo(name, None, socket.AF_INET)
    }:
        p.error("Mac 局域网名称与接口不匹配")
    env = Runtime(args.space)
    args.host, args.port, args.mode, args.source, args.device_only = (
        address,
        PORT,
        "local",
        "camera",
        True,
    )
    args.cert, args.key = credentials(env.root, name)
    stream = CameraStream(0)
    args.receiver = Receiver(name, stream)
    env.settings["camera"] = {"stream": f"http://127.0.0.1:{stream.server.server_port}/stream"}
    print(f"Mac 本地模型 https://{name}:{PORT} · 仅限已配对设备 · Ctrl+C 关闭", flush=True)
    try:
        serve(env, args)
    finally:
        stream.close()
        (env.root / "access.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
