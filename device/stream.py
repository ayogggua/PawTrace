# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-ccbea9f460b299e5
"""Serve the most recent clean JPEG to a single loopback reader."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(3)
        super().setup()

    def log_message(self, *args):
        pass

    def chunk(self, body):
        self.wfile.write(b"%x\r\n" % len(body))
        self.wfile.write(body)
        self.wfile.write(b"\r\n")

    def do_GET(self):
        source = self.server.source
        if self.path != "/stream" or self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site"):
            self.send_error(404)
            return
        if not source.reader.acquire(blocking=False):
            self.send_error(409)
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=pineacam")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            source.connections += 1
            source.requested.set()
            seq = source.sequence
            while True:
                with source.ready:
                    if not source.ready.wait_for(
                        lambda last=seq: source.closed or source.sequence != last, 3
                    ):
                        break
                    if source.closed:
                        break
                    seq, jpeg = source.sequence, source.jpeg
                header = b"--pineacam\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(
                    jpeg
                )
                self.chunk(header + jpeg + b"\r\n")
                source.sent += 1
                source.sent_bytes += len(jpeg)
            self.chunk(b"--pineacam--\r\n")
            self.chunk(b"")
        except OSError:
            pass
        finally:
            source.requested.clear()
            with source.ready:
                source.jpeg = None
            source.reader.release()


class CameraStream:
    def __init__(self, port, fps=12):
        self.ready = threading.Condition()
        self.requested = threading.Event()
        self.reader = threading.Lock()
        self.closed = False
        self.jpeg = None
        self.sequence = self.sent = self.sent_bytes = self.connections = 0
        self.next_frame = 0
        self.period = 1 / fps
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.server.source = self
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.15,), daemon=True)
        self.thread.start()

    def publish(self, frame):
        now = time.monotonic()
        if not self.requested.is_set() or now < self.next_frame:
            return
        self.next_frame = (
            now if now - self.next_frame > self.period else self.next_frame
        ) + self.period
        # Encode before drawing the touch interface. Keep exactly one compressed frame.
        self.publish_jpeg(bytes(frame.to_jpeg(quality=82).to_bytes()))

    def publish_jpeg(self, jpeg):
        if not jpeg or len(jpeg) > 1024 * 1024:
            return
        with self.ready:
            if self.closed or not self.requested.is_set():
                return
            self.jpeg = jpeg
            self.sequence += 1
            self.ready.notify_all()

    def close(self):
        with self.ready:
            self.closed = True
            self.jpeg = None
            self.ready.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
