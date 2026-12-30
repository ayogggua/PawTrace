# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-dff6604b6c45fa48
import argparse
import asyncio
import time

from . import REVIEW_ID, __version__


def capture(env, args):
    from .session import Session

    session = Session(env, args.source, args.mode)
    try:
        session.open()
        if args.mode == "private" and not session.model.ready:
            raise SystemExit(f"私有模型未就绪，未开始回放。{session.mode_status()}")
        started = time.monotonic()
        sid = session.start("capture")["session_id"]
        last = None
        while session.sid and time.monotonic() - started < args.seconds:
            try:
                state = session.status(sid)
            except LookupError:
                break
            status = (
                state["status"],
                state["analysis_status"],
                state["model_connection"],
                state.get("recording_active_count", 0),
                state.get("recording_saved_count", 0),
            )
            if last != status:
                print(round(time.monotonic() - started, 2), *status, flush=True)
                last = status
            time.sleep(0.25)
        if session.sid:
            session.stop(sid)
        session.store._queue.join()
        rows = session.store.list(session.scope, limit=100)["items"]
        count = 0
        for row in rows:
            if row["session_id"] == sid:
                count += 1
                detail = session.store.get(session.scope, row["id"])
                reviews = detail.get("reviews", [])
                print(
                    row["summary"],
                    row["observation_count"],
                    row["event_duration_seconds"],
                    row["clip_status"],
                    row.get("clip_frame_count"),
                    row.get("clip_complete"),
                    "复核采纳",
                    f"{sum(bool(r.get('applied')) for r in reviews)}/{len(reviews)}",
                    row.get("end_reason"),
                )
        if count and session.semantic_time is None:
            print("服务端生成了行为事件，但实时跟踪未显示对应行为，请核对画面中的物种与目标框。")
        if not count and args.mode != "identity":
            print("本次没有生成行为事件。")
        if session.input_failed:
            raise SystemExit("视频输入中断，本次不可用于完整样片验收。")
        if args.mode == "private" and not session.model.ready:
            raise SystemExit(f"私有模型分析中断，本次只保留已得到的结果。{session.mode_status()}")
    finally:
        asyncio.run(session.close())


def main():
    parser = argparse.ArgumentParser(prog="python -B -m gateway")
    parser.add_argument("--version", action="version", version=f"PawTrace {__version__} · {REVIEW_ID}")
    parser.add_argument("--space", default="demo")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor")
    doctor.add_argument(
        "--check-private", action="store_true", help="校验私有模型鉴权、型号和联合分析配置，不上传画面"
    )
    server = commands.add_parser("serve")
    server.add_argument("source")
    server.add_argument("--mode", choices=("identity", "local", "private"), default="local")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=18765)
    server.add_argument("--cert")
    server.add_argument("--key")
    issue = commands.add_parser("issue")
    issue.add_argument("--seconds", type=int, default=3600)
    commands.add_parser("revoke")
    run = commands.add_parser("capture")
    run.add_argument("source")
    run.add_argument("--mode", choices=("identity", "local", "private"), default="local")
    run.add_argument("--seconds", type=int, default=300)
    add = commands.add_parser("add", help="登记已获本机分析许可的视频")
    add.add_argument("source")
    add.add_argument("file")
    add.add_argument("--credit", required=True)
    add.add_argument("--allow-private", action="store_true", help="该视频另获私有模型节点推理许可")
    enroll = commands.add_parser("enroll")
    enroll.add_argument("species", choices=["cat", "dog"])
    enroll.add_argument("name")
    enroll.add_argument("source")
    resolve = commands.add_parser("resolve")
    resolve.add_argument("job")
    resolve.add_argument("decision")
    resolve.add_argument("action", choices=["skip", "create", "merge"])
    resolve.add_argument("--name", default="")
    args = parser.parse_args()
    from .runtime import Runtime

    if args.command in ("issue", "revoke"):
        from .access import issue as grant
        from .access import revoke

        return grant(args.space, args.seconds) if args.command == "issue" else revoke(args.space)
    env = Runtime(args.space, args.device)
    if args.command == "doctor":
        env.doctor()
        if args.check_private:
            from .inference import Model

            model = Model(env, "private")
            try:
                model.open()
                if not model.ready or not model.analysis():
                    raise SystemExit(f"私有模型未通过检查。{model.reason}")
                print("Private model ready", model.config["model"])
            finally:
                model.close()
    elif args.command == "capture":
        capture(env, args)
    elif args.command == "serve":
        from .api import serve

        serve(env, args)
    elif args.command == "add":
        env.register(args.source, args.file, args.credit, args.allow_private)
    elif args.command in ("enroll", "resolve"):
        env.archive(args)


if __name__ == "__main__":
    main()
