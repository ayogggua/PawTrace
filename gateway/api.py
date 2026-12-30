# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-87279aafb25832c9
import asyncio
import re
import shutil
import time
from contextlib import asynccontextmanager, suppress
from datetime import date
from functools import lru_cache
from typing import Annotated

import cv2
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .access import COOKIE, Access
from .records import Records, today
from .runtime import PROJECT
from .session import Session


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,96}$")
    scene_mode: StrictBool = False


class Stop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(pattern=r"^live-[0-9a-f]{32}$")


class SceneMode(Stop):
    enabled: StrictBool


def failure(code, status):
    return JSONResponse({"error": code}, status_code=status, headers={"Cache-Control": "no-store"})


def _draw_pet_box(frame, x, y, right, bottom, species, color):
    """Draw a rounded species-aware tracking frame (cat ears / dog ears)."""
    import numpy as np

    w, h = right - x, bottom - y
    r = max(4, min(16, w // 6, h // 6))
    # Rounded border segments
    cv2.line(frame, (x + r, y), (right - r, y), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x + r, bottom), (right - r, bottom), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x, y + r), (x, bottom - r), color, 2, cv2.LINE_AA)
    cv2.line(frame, (right, y + r), (right, bottom - r), color, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (x + r, y + r), (r, r), 180, 0, 90, color, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (right - r, y + r), (r, r), 270, 0, 90, color, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (x + r, bottom - r), (r, r), 90, 0, 90, color, 2, cv2.LINE_AA)
    cv2.ellipse(frame, (right - r, bottom - r), (r, r), 0, 0, 90, color, 2, cv2.LINE_AA)
    # Minimalist species ears on top edge when there is vertical headroom
    if w >= 64 and y >= 15:
        ear_w = min(20, max(12, w // 9))
        ear_h = min(12, max(8, ear_w * 3 // 5))
        left_x = x + r + 4
        right_x = min(right - r - ear_w - 4, left_x + ear_w + max(12, ear_w))
        if right_x > left_x + ear_w:
            if species == "cat":
                for ex in (left_x, right_x):
                    pts = np.array(
                        [[ex, y], [ex + ear_w // 2, y - ear_h], [ex + ear_w, y]], dtype=np.int32
                    )
                    cv2.fillPoly(frame, [pts], (28, 21, 23))
                    cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)
            else:
                for ex in (left_x, right_x):
                    cx = ex + ear_w // 2
                    cv2.ellipse(
                        frame, (cx, y), (ear_w // 2, ear_h), 180, 0, 180, (28, 21, 23), -1, cv2.LINE_AA
                    )
                    cv2.ellipse(
                        frame, (cx, y), (ear_w // 2, ear_h), 180, 0, 180, color, 2, cv2.LINE_AA
                    )


def mark_tracks(image, stamp, stream, local):
    """Draw only recent geometry in source coordinates, without renewing a device lease."""
    state = stream.status()
    if local:
        local.update(state)
    width, height = state["result_frame_width"], state["result_frame_height"]
    age = state.get("result_age_ms")
    if (
        state["analysis_status"] != "running"
        or not width
        or not height
        or age is None
        or age >= state["overlay_ttl_ms"]
        or state.get("pet_gate_status") in {"waiting", "holding"}
    ):
        return image
    # Do not project results from a future frame or an old stream onto this frame.
    if abs((time.perf_counter() - stamp) * 1000 - age) >= state["overlay_ttl_ms"]:
        return image
    frame = image.copy()
    h, w = frame.shape[:2]
    # Direction C BGR palette: warm apricot amber for cats, soft sky blue for dogs
    colors = {"cat": (105, 186, 255), "dog": (255, 197, 142)}
    inks = {"cat": (10, 22, 36), "dog": (48, 30, 15)}
    for subject in state["subjects"][:4]:
        box = subject.get("bbox_xyxy")
        species = subject.get("category")
        if not box or species not in colors:
            continue
        x, y, right, bottom = [
            max(0, min(limit - 1, round(coord * limit / ref)))
            for coord, limit, ref in zip(box, (w, h, w, h), (width, height, width, height), strict=True)
        ]
        if right <= x + 8 or bottom <= y + 8:
            continue
        color = colors[species]
        _draw_pet_box(frame, x, y, right, bottom, species, color)
        if len(state["subjects"]) > 1 and subject.get("track_id"):
            label = str(subject["track_id"])
            tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)[0]
            bw, bh = max(30, tw + 16), 30
            bx = max(0, min(right - bw - 6, w - bw))
            by = max(2, y - bh // 2) if y >= bh // 2 + 2 else y + 6
            r = bh // 2
            cv2.rectangle(frame, (bx + r, by), (bx + bw - r, by + bh), color, -1, cv2.LINE_AA)
            cv2.circle(frame, (bx + r, by + r), r, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (bx + bw - r, by + r), r, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                label,
                (bx + (bw - tw) // 2, by + (bh + th) // 2 - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                inks[species],
                2,
                cv2.LINE_AA,
            )
    return frame


def stream_frames(session, sid, allowed):
    seq = last_check = 0
    while session.sid == sid and not session.stopping.is_set():
        now = time.monotonic()
        if now - last_check >= 1:
            if not allowed():
                break
            last_check = now
        entry, replay, local = session.entry, session.replay, session.local
        frame = entry.stream.preview_frame(sid) if entry else None
        if not frame or replay and replay.ended:
            break
        n, stamp, image = frame
        if image is not None and time.perf_counter() - stamp > 3:
            break
        if image is None or seq == n:
            time.sleep(0.016)
            continue
        seq = n
        if image.shape[1] > 640:
            image = cv2.resize(image, (640, round(image.shape[0] * 640 / image.shape[1])))
        image = mark_tracks(image, stamp, entry.stream, local)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            yield (
                b"--camera\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(jpeg.size).encode()
                + b"\r\n\r\n"
                + jpeg.tobytes()
                + b"\r\n"
            )
    yield b"--camera--\r\n"


def create_app(env, args):
    preview = args.host == "127.0.0.1" and not getattr(args, "device_only", False)
    receiver = getattr(args, "receiver", None)
    access = Access(getattr(args, "access_root", env.root), preview)
    session = Session(env, args.source, args.mode)
    records = Records(session)

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(session.channels.reap())
        try:
            await asyncio.to_thread(session.open)
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await session.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=[args.host, receiver.name] if receiver else [args.host]
    )

    @app.middleware("http")
    async def private(request, next_call):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return failure("FORBIDDEN", 403)
        if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
            return failure("FORBIDDEN", 403)
        if request.method == "POST":
            if getattr(args, "history", None):
                return failure("HISTORY_READ_ONLY", 403)
            length = request.headers.get("content-length", "0")
            maximum = receiver.limits.get(request.url.path, 1024) if receiver else 1024
            if (
                not length.isascii()
                or not length.isdigit()
                or len(length) > 8
                or int(length) > maximum
                or "transfer-encoding" in request.headers
            ):
                return failure("INVALID_REQUEST", 413)
        response = await next_call(request)
        response.headers.update(
            {
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; img-src 'self' data:",
            }
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return failure("INVALID_REQUEST", 422)

    @app.exception_handler(LookupError)
    @app.exception_handler(FileNotFoundError)
    async def missing(request, error):
        return failure("NOT_FOUND", 404)

    @app.exception_handler(RuntimeError)
    async def conflict(request, error):
        reason = str(error)
        if reason == "STORAGE_LOW":
            return failure(reason, 507)
        return failure(
            reason if reason in {"BUSY", "STOPPING", "PROCESSING", "CLIP_FAILED"} else "UNAVAILABLE",
            409,
        )

    @app.exception_handler(ValueError)
    @app.exception_handler(OSError)
    async def unavailable(request, error):
        return failure("UNAVAILABLE", 503)

    def authenticated(request: Request):
        if not access.allowed(request.headers.get("authorization"), request.cookies.get(COOKIE)):
            raise HTTPException(status_code=401, detail="UNAUTHORIZED")

    api = APIRouter(prefix="/api/device", dependencies=[Depends(authenticated)])

    @lru_cache(maxsize=1)
    def cover():
        video = cv2.VideoCapture(str(session.path), cv2.CAP_FFMPEG)
        try:
            ok, image = video.read()
            if not ok:
                raise FileNotFoundError()
            h, w = image.shape[:2]
            image = cv2.resize(image, (640, max(1, round(640 * h / w))))
            return cv2.imencode(".jpg", image)[1].tobytes()
        finally:
            video.release()

    @api.get("/cover")
    def poster():
        if not session.is_file:
            raise FileNotFoundError()
        return Response(cover(), media_type="image/jpeg")

    @api.get("/health")
    def health():
        ready = env.ready()
        resources = {
            s: bool(ready[s] and any(p[0] == s for p in records.by_alias.values())) for s in ready
        }
        channel = session.channels.catalog(session.scope)["channels"][0]
        return dict(
            camera=channel["status"],
            engine="mac-local" if receiver else "gateway",
            v2_features=bool(receiver and receiver.has_features),
            source="replay" if session.is_file else "camera",
            scene_mode=session.scene_mode,
            session_id=session.sid,
            input_failed=session.input_failed,
            identity=resources,
            model=session.model.ready,
            model_error=session.model.reason,
            date=today().isoformat(),
            storage=bool(shutil.which("ffmpeg") and shutil.disk_usage(env.logs).free >= 256 * 1024**2),
        )

    @api.post("/start")
    def start(body: Start):
        if shutil.disk_usage(env.logs).free < 256 * 1024**2:
            raise RuntimeError("STORAGE_LOW")
        if receiver:
            return receiver.start(session, body.request_id, body.scene_mode)
        return session.start(body.request_id, scene=body.scene_mode)

    @api.post("/scene")
    def scene(body: SceneMode):
        session.select_scene(body.session_id, body.enabled)
        return {"scene_mode": session.scene_mode}

    @api.get("/status")
    def status(session_id: str):
        return records.status(session_id)

    @api.get("/pets")
    def pets(day: Annotated[date | None, Query(alias="date")] = None):
        return records.pets(day or today())

    @api.get("/portrait")
    def portrait(id: str):
        return FileResponse(records.portrait(id), media_type="image/jpeg")

    @api.get("/events")
    def events(
        pet_id: str,
        day: Annotated[date | None, Query(alias="date")] = None,
        page: int = Query(1, ge=1),
        limit: int = Query(4, ge=1, le=50),
    ):
        return records.events(pet_id, day or today(), page, limit)

    @api.get("/event")
    def event(id: str):
        return records.event(id)

    @api.get("/media")
    def media(request: Request, id: str):
        value = request.headers.get("range")
        if value and not re.fullmatch(r"bytes=(?:[0-9]{1,18}-[0-9]{0,18}|-[0-9]{1,18})", value):
            return failure("INVALID_RANGE", 416)
        path = records.media(id)
        authenticated(request)
        return FileResponse(path, media_type="video/mp4")

    @api.get("/preview")
    def live(request: Request, session_id: str):
        if not session.sid or session.sid != session_id:
            raise LookupError()
        auth = request.headers.get("authorization")
        cookie = request.cookies.get(COOKIE)
        return StreamingResponse(
            stream_frames(session, session_id, lambda: access.allowed(auth, cookie)),
            media_type="multipart/x-mixed-replace; boundary=camera",
        )

    @api.post("/stop")
    def stop(body: Stop):
        session.stop(body.session_id)
        return {"status": "stopped"}

    if receiver:
        receiver.attach(api, session, records)
    app.include_router(api)
    if preview:

        @app.post("/connect")
        def connect(request: Request, response: Response):
            if request.headers.get("x-preview") != "1" or request.headers.get("origin") != str(
                request.base_url
            ).rstrip("/"):
                raise HTTPException(403)
            response.set_cookie(
                COOKIE,
                access.cookie(),
                httponly=True,
                secure=bool(args.cert),
                samesite="strict",
                max_age=3600,
                path="/api/device",
            )
            return {"date": today().isoformat()}

        @app.get("/")
        def index():
            return FileResponse(PROJECT / "preview/index.html")

        @app.get("/app.js")
        def js():
            return FileResponse(PROJECT / "preview/app.js", media_type="text/javascript")

        @app.get("/screen.css")
        def css():
            return FileResponse(PROJECT / "preview/screen.css")

    return app


def serve(env, args):
    import ipaddress

    import uvicorn

    if (
        not ipaddress.ip_address(args.host).is_private
        or args.host == "0.0.0.0"
        or (args.host != "127.0.0.1" and not args.cert)
        or bool(args.cert) != bool(args.key)
    ):
        raise ValueError("真机需指定专用私网 IP、HTTPS 证书和私钥")
    uvicorn.run(
        create_app(env, args),
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=False,
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
        access_log=False,
        server_header=False,
    )
