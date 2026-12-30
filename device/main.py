# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-060de755141c9c14
"""MaixPy entry point for the removable PineaCam terminal application."""

import argparse
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVIEW_ID = "PT-4A97420EE2B86897A6C2"


def run(args):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    from client import DeviceClient
    from modes import Modes
    from stream import CameraStream
    from terminal import Link, Terminal
    from maix import app, camera, display, image, touchscreen

    try:
        from maix import video
    except ImportError:
        video = None

    font = next(
        (
            p
            for p in (
                Path(args.font),
                Path("/maixapp/share/font/SourceHanSansCN-Regular.otf"),
                Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            )
            if p.is_file()
        ),
        None,
    )
    if font is None:
        raise RuntimeError("Missing CJK font; supply --font on the device")
    image.load_font("pet_ui", str(font), size=22)
    image.load_font("pet_sm", str(font), size=17)
    image.load_font("pet_lg", str(font), size=25)
    stop = False

    def finish(signum, frame):
        nonlocal stop
        stop = True

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, finish)
    if args.watch_stdin:

        def watch():
            try:
                os.read(0, 1)
            finally:
                finish(None, None)

        threading.Thread(target=watch, name="ssh-lifetime", daemon=True).start()

    client = None
    if not args.standalone and (args.watch_stdin or args.history):
        client = DeviceClient(
            "127.0.0.1", args.gateway_port, str(ROOT / "ca.pem"), ROOT / "device.token"
        )
        health = client.health()
        if (health["source"] == "replay") != args.history:
            raise RuntimeError("Device mode does not match gateway source")

    screen = display.Display()
    if (screen.width(), screen.height()) != (640, 480):
        raise RuntimeError(f"Unexpected display dimensions {screen.width()} x {screen.height()}")
    touch = touchscreen.TouchScreen()
    cam = None if args.history else camera.Camera(640, 480)
    stream = link = ui = None
    count = 0
    started = last = time.monotonic()
    try:
        if client:
            if not args.history:
                stream = CameraStream(args.stream_port)
            link = Link(client, str(ROOT), health)
        modes = None if args.history else Modes(ROOT, mac=bool(link))
        ui = Terminal(image, video, link, "pet_ui", modes)
        if args.history:
            ui.go("pets")
        print("Terminal ready", screen.width(), screen.height(), "MaixPy", flush=True)
        while not (stop or app.need_exit() or ui.exit):
            now = time.monotonic()
            if args.seconds and now - started >= args.seconds:
                break
            frame = cam.read() if cam else image.Image(640, 480)
            if frame is None:
                time.sleep(0.01)
                continue
            ui.tap(*touch.read())
            if ui.exit:
                break
            if modes:
                if stream and modes.mode == "mac" and link.lease and link.client.session:
                    stream.publish(frame)
                modes.step(frame)
            screen.show(ui.draw(frame))
            count += 1
            if now - last >= 10:
                print(
                    "Display fps",
                    round(count / (now - last), 1),
                    "JPEG sent",
                    stream.sent if stream else modes.sent if modes else 0,
                    "bytes",
                    stream.sent_bytes if stream else modes.sent_bytes if modes else 0,
                    "readers",
                    stream.connections if stream else 0,
                    "touches",
                    ui.touch_count,
                    flush=True,
                )
                last, count = now, 0
            # The static progress page shares both CPU cores with the identity encoders.
            saving_cat = (
                modes and ui.page == "saving" and not modes.align_faces
                and modes.profiles.local and modes.profiles.selected["species"] == "cat"
            )
            fps = 8 if saving_cat else 24
            time.sleep(max(0.001, 1 / fps - (time.monotonic() - now)))
    finally:
        if ui:
            if ui.modes:
                ui.modes.shutdown()
            if ui.player:
                ui.player.close()
            ui.player = None
        if stream:
            stream.close()
        if ui and ui.link:
            ui.link.close()
        elif link:
            link.close()
        if cam:
            cam.close()
        print("Terminal closed", round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", action="version", version=f"PawTrace 0.7.0 · {REVIEW_ID}")
    parser.add_argument("--stream-port", type=int, default=18881)
    parser.add_argument("--gateway-port", type=int, default=18882)
    parser.add_argument("--seconds", type=int, default=0)
    parser.add_argument("--font", default="")
    parser.add_argument("--watch-stdin", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--standalone", action="store_true")
    group.add_argument("--history", action="store_true")
    run(parser.parse_args([arg for arg in sys.argv[1:] if arg]))
