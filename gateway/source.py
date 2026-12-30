# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-a6cddd7a9473b54a
"""One finite, silent MJPEG stream on a kernel-assigned loopback port."""

import http.server
import ipaddress
import subprocess
import threading
import time
from urllib.parse import urlsplit


def camera_url(settings):
    url = settings.get("camera", {}).get("stream", "")
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path != "/stream"
        or parsed.query
        or parsed.fragment
        or not ipaddress.ip_address(parsed.hostname).is_private
    ):
        raise ValueError("设备仅支持绑定至隔离网络的 MJPEG 地址")
    return url


class Replay:
    def __init__(self, path):
        self.path = path
        self.proc = None
        self.ended = None
        self.failed = False
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.lock = threading.Lock()
        replay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/stream" or replay.stop.is_set() or replay.ended:
                    self.close_connection = True
                    self.send_error(410)
                    return
                replay.send(self)

        self.http = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/stream"
        self.thread = threading.Thread(target=self.http.serve_forever, args=(0.1,), daemon=True)
        self.thread.start()

    def send(self, handler):
        try:
            # Keep the startup grace period below OpenCV's five second open timeout.
            self.ready.wait(3)
            with self.lock:
                if self.stop.is_set():
                    return
                self.proc = subprocess.Popen(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-re",
                        "-readrate_initial_burst",
                        "0",
                        "-protocol_whitelist",
                        "file,pipe",
                        "-i",
                        self.path,
                        "-map",
                        "0:v:0",
                        "-an",
                        "-vf",
                        "fps=12,scale=640:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                        "pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1",
                        "-c:v",
                        "mjpeg",
                        "-q:v",
                        "5",
                        "-f",
                        "mpjpeg",
                        "-boundary_tag",
                        "pineacam",
                        "pipe:1",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            handler.connection.settimeout(5)
            handler.send_response(200)
            handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=pineacam")
            handler.send_header("Cache-Control", "no-store")
            handler.send_header("Connection", "close")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            while not self.stop.is_set():
                block = self.proc.stdout.read1(65536)
                if not block:
                    break
                handler.wfile.write(f"{len(block):x}\r\n".encode() + block + b"\r\n")
            if not self.stop.is_set():
                handler.wfile.write(b"0\r\n\r\n")
        except OSError:
            self.failed = not self.stop.is_set()
        finally:
            if self.proc:
                self.proc.stdout.close()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
                if self.proc.returncode and not self.stop.is_set():
                    self.failed = True
            self.ended = time.monotonic()

    def close(self):
        self.stop.set()
        self.ready.set()
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=6)
