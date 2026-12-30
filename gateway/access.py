# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-3a8942813dc89d39
"""A revocable credential per private device. Never put credentials into URLs."""

import hashlib
import hmac
import json
import os
import re
import secrets
import time

from .runtime import HOME, private_dir, save_json

COOKIE = "pineacam_preview"


def directory(space):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", space):
        raise ValueError("实例名无效")
    os.umask(0o077)
    return private_dir(private_dir(private_dir(HOME) / "spaces") / space)


def issue(space, seconds):
    root = directory(space)
    if not 1 <= seconds <= 86400:
        raise ValueError("有效期须在 1 秒至 24 小时之间")
    value = secrets.token_urlsafe(32)
    save_json(
        root / "access.json",
        dict(sha256=hashlib.sha256(value.encode()).hexdigest(), expires=time.time() + seconds),
    )
    temp = root / "device.tmp"
    temp.write_text(value)
    temp.replace(root / "device.token")
    print("设备凭证已签发至实例目录的 device.token，有效秒数", seconds)


def revoke(space):
    root = directory(space)
    (root / "access.json").unlink(missing_ok=True)
    (root / "device.token").unlink(missing_ok=True)
    (root / "preview.epoch").touch()
    print("设备及预览凭证已撤销")


class Access:
    def __init__(self, root, preview):
        self.root = root
        self.preview = preview
        self.secret = secrets.token_bytes(32)
        self.epoch = root / "preview.epoch"
        self.epoch.touch()

    def signature(self, expires):
        payload = f"{self.epoch.stat().st_mtime_ns}|{expires}".encode()
        return hmac.digest(self.secret, payload, "sha256").hex()

    def cookie(self):
        expires = int(time.time()) + 3600
        return f"{expires}.{self.signature(expires)}"

    def allowed(self, header, cookie):
        try:
            if header:
                prefix, _, value = header.partition(" ")
                if prefix.lower() != "bearer" or not value:
                    return False
                record = json.loads((self.root / "access.json").read_text())
                return record["expires"] > time.time() and hmac.compare_digest(
                    record["sha256"], hashlib.sha256(value.encode()).hexdigest()
                )
            if self.preview and cookie:
                expires, _, sig = cookie.partition(".")
                return int(expires) > time.time() and hmac.compare_digest(sig, self.signature(expires))
        except (ValueError, TypeError, OSError, KeyError):
            pass
        return False
