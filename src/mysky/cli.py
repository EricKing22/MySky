"""Unified CLI entry point for MySky (`mysky gateway|run|ui|demo|doctor`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import re
import sys
from dataclasses import replace

import uvicorn

from . import __version__
from .client import MySkyController
from .config import AppSettings, same_gateway_origin
from .duplex.bench import run_duplex_bench
from .gateway import create_gateway_app
from .protocol import DesktopAction
from .runtime import LocalDesktopRuntime, VirtualDesktopRuntime, doctor_checks
from .ui_server import DEFAULT_UI_PORT, create_ui_app

_LOG_QUERY_RE = re.compile(r"(/[^\s\"']*)\?[^\s\"']*")


class _RedactUiLogsFilter(logging.Filter):
    """Strip query strings and redact the UI session token from Uvicorn server logs."""

    def __init__(self, secret_token: str) -> None:
        super().__init__()
        self._secret = secret_token

    def _scrub(self, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = _LOG_QUERY_RE.sub(r"\1", value)
        if self._secret and self._secret in cleaned:
            cleaned = cleaned.replace(self._secret, "[REDACTED]")
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = str(self._scrub(record.msg))
        if isinstance(record.args, tuple):
            record.args = tuple(self._scrub(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._scrub(v) for k, v in record.args.items()}
        return True


def _install_ui_log_redaction(secret_token: str) -> _RedactUiLogsFilter:
    flt = _RedactUiLogsFilter(secret_token)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).addFilter(flt)
    return flt


def _cli_confirm(action: DesktopAction, reason: str) -> bool:
    """Prompt an interactive terminal user before destructive actions in supervised mode."""
    if not sys.stdin.isatty():
        return False
    print(
        f"[MySky Confirm] {reason} -> {action.to_dict()} [y/N]: ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    try:
        answer = input().strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mysky", description="MySky real-time desktop control framework"
    )
    parser.add_argument("--version", action="version", version=f"mysky {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    gw = sub.add_parser("gateway", help="Start the MySky HTTP/WebSocket gateway")
    gw.add_argument(
        "--host", default=None, help="Bind host (default: MYSKY_GATEWAY_HOST or 127.0.0.1)"
    )
    gw.add_argument(
        "--port", type=int, default=None, help="Bind port (default: MYSKY_GATEWAY_PORT or 8000)"
    )
    gw.add_argument("--provider", choices=["openai_compat", "mock", "duplex"], default=None)
    gw.add_argument("--model-base-url", default=None)
    gw.add_argument("--model", default=None)
    gw.add_argument(
        "--duplex-url", default=None, help="External Realtime full-duplex WebSocket URL"
    )
    gw.add_argument("--duplex-model", default=None, help="External full-duplex model name")
    gw.add_argument("--duplex-profile", choices=["aura_silent", "minicpm_tdm"], default=None)
    gw.add_argument("--duplex-mode", choices=["single", "dual"], default=None)
    gw.add_argument(
        "--duplex-persistent-session",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse a persistent per-session duplex WebSocket across turns (default: env or true)",
    )
    gw.add_argument(
        "--duplex-max-session-turns",
        type=int,
        default=None,
        help="Maximum turns per persistent duplex WebSocket before rebase (default: env or 20)",
    )
    gw.add_argument(
        "--duplex-action-format",
        choices=["skydive_17", "json"],
        default=None,
        help="Single-brain duplex action format (default: env or skydive_17)",
    )
    gw.add_argument(
        "--duplex-native-audio",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable native PCM16 audio streaming on persistent duplex sessions (default: env or true)",
    )
    gw.add_argument(
        "--duplex-video-stream-fps",
        type=float,
        default=None,
        help="Live desktop video frame push rate in FPS, clamped to 0.0..4.0 (default: env or 1.5)",
    )

    run = sub.add_parser("run", help="Run a desktop goal against a MySky gateway")
    run.add_argument("goal", help="Natural-language desktop goal")
    run.add_argument("--gateway-url", default=None)
    run.add_argument("--mode", choices=["supervised", "guide", "autonomous"], default=None)
    run.add_argument(
        "--duplex-mode",
        choices=["single", "dual"],
        default=None,
        help="Requested full-duplex mode when targeting a duplex gateway (default: single)",
    )
    run.add_argument(
        "--virtual", action="store_true", help="Use headless virtual desktop instead of OS display"
    )
    run.add_argument(
        "--ax-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable foreground UI accessibility tree context (overrides MYSKY_AX_TREE_ENABLED)",
    )

    bench = sub.add_parser("duplex-bench", help="Run a synthetic offline full-duplex benchmark")
    bench.add_argument("--profile", choices=["aura_silent", "minicpm_tdm"], default="aura_silent")
    bench.add_argument("--mode", choices=["single", "dual"], default="single")
    bench.add_argument(
        "--duplex-action-format",
        choices=["skydive_17", "json"],
        default="skydive_17",
        help="Single-brain duplex action format to benchmark (default: skydive_17)",
    )
    bench.add_argument(
        "--duplex-native-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable native audio streaming in benchmark settings (default: true)",
    )
    bench.add_argument(
        "--duplex-video-stream-fps",
        type=float,
        default=1.5,
        help="Video stream FPS setting in benchmark, clamped to 0.0..4.0 (default: 1.5)",
    )

    ui = sub.add_parser("ui", help="Start the local UI daemon for the MySky desktop capsule")
    ui.add_argument(
        "--host", default="127.0.0.1", help="Loopback bind host (127.0.0.1, localhost, or ::1)"
    )
    ui.add_argument(
        "--port",
        type=int,
        default=DEFAULT_UI_PORT,
        help=f"Bind port (default: {DEFAULT_UI_PORT}; use 0 for ephemeral)",
    )
    ui.add_argument("--gateway-url", default=None, help="Target MySky gateway WebSocket URL")
    ui.add_argument(
        "--virtual", action="store_true", help="Use headless virtual desktop instead of OS display"
    )
    ui.add_argument(
        "--ax-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable foreground UI accessibility tree context (overrides MYSKY_AX_TREE_ENABLED)",
    )

    sub.add_parser("demo", help="Run a self-contained offline virtual desktop demo")
    sub.add_parser("doctor", help="Inspect OS display and input runtime readiness")
    return parser


async def _run_demo() -> int:
    settings = AppSettings.from_env()
    settings = replace(
        settings,
        model=replace(settings.model, provider="mock"),
        duplex=replace(settings.duplex, mode="single"),
        safety=replace(settings.safety, mode="autonomous"),
    )
    app = create_gateway_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        sock = server.servers[0].sockets[0]
        port = sock.getsockname()[1]
        runtime = VirtualDesktopRuntime()
        ctrl = MySkyController(runtime, settings)
        summary = await ctrl.run_goal(
            "Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        print(
            json.dumps(
                {
                    "completed": summary.completed,
                    "steps": summary.steps,
                    "reason": summary.reason,
                    "confirm_clicks": runtime.buttons[0].clicked_count,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if summary.completed and runtime.buttons[0].clicked_count == 1 else 1
    finally:
        server.should_exit = True
        await task


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "doctor":
        print(json.dumps(doctor_checks(), ensure_ascii=False, indent=2))
        return 0

    try:
        settings = AppSettings.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "demo":
        return asyncio.run(_run_demo())

    if args.command == "duplex-bench":
        if not math.isfinite(args.duplex_video_stream_fps) or not (
            0.0 <= args.duplex_video_stream_fps <= 4.0
        ):
            print(
                "Configuration error: --duplex-video-stream-fps must be within 0.0..4.0",
                file=sys.stderr,
            )
            return 2
        report = asyncio.run(
            run_duplex_bench(
                profile=args.profile,
                mode=args.mode,
                action_format=args.duplex_action_format,
                native_audio_input=args.duplex_native_audio,
                video_stream_fps=args.duplex_video_stream_fps,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        ok = (
            report["silent_gate_noop"]
            and report["confirm_clicks"] == 1
            and report["audio_uploads"] == 1
            and report["utterance_cache_entries"] == 1
            and report["ws_connections"] == 1
        )
        return 0 if ok else 1

    if args.command == "gateway":
        if args.duplex_max_session_turns is not None and args.duplex_max_session_turns < 1:
            print("Configuration error: --duplex-max-session-turns must be >= 1", file=sys.stderr)
            return 2
        if args.duplex_video_stream_fps is not None and (
            not math.isfinite(args.duplex_video_stream_fps)
            or not (0.0 <= args.duplex_video_stream_fps <= 4.0)
        ):
            print(
                "Configuration error: --duplex-video-stream-fps must be within 0.0..4.0",
                file=sys.stderr,
            )
            return 2
        gw = replace(
            settings.gateway,
            host=args.host or settings.gateway.host,
            port=args.port if args.port is not None else settings.gateway.port,
        )
        mdl = replace(
            settings.model,
            provider=args.provider or settings.model.provider,
            base_url=args.model_base_url or settings.model.base_url,
            model=args.model or settings.model.model,
        )
        dpx = replace(
            settings.duplex,
            ws_url=args.duplex_url or settings.duplex.ws_url,
            model=args.duplex_model or settings.duplex.model,
            profile=args.duplex_profile or settings.duplex.profile,
            mode=args.duplex_mode or settings.duplex.mode,
            persistent_session=(
                args.duplex_persistent_session
                if args.duplex_persistent_session is not None
                else settings.duplex.persistent_session
            ),
            max_session_turns=(
                args.duplex_max_session_turns
                if args.duplex_max_session_turns is not None
                else settings.duplex.max_session_turns
            ),
            action_format=args.duplex_action_format or settings.duplex.action_format,
            native_audio_input=(
                args.duplex_native_audio
                if args.duplex_native_audio is not None
                else settings.duplex.native_audio_input
            ),
            video_stream_fps=(
                args.duplex_video_stream_fps
                if args.duplex_video_stream_fps is not None
                else settings.duplex.video_stream_fps
            ),
        )
        app = create_gateway_app(replace(settings, gateway=gw, model=mdl, duplex=dpx))
        uvicorn.run(app, host=gw.host, port=gw.port)
        return 0

    if args.command == "ui":
        host = (args.host or "127.0.0.1").strip()
        if host.lower() not in {"127.0.0.1", "localhost", "::1"}:
            print(
                f"Refusing to bind local UI daemon to non-loopback host {host!r}; "
                "use 127.0.0.1, localhost, or ::1.",
                file=sys.stderr,
            )
            return 2
        target_gw = args.gateway_url or settings.gateway_url
        gw_cfg = settings.gateway
        if (
            args.gateway_url
            and gw_cfg.auth_token
            and not same_gateway_origin(args.gateway_url, settings.gateway_url)
        ):
            gw_cfg = replace(gw_cfg, auth_token="")
        ax_cfg = (
            replace(settings.ax_tree, enabled=bool(args.ax_tree))
            if args.ax_tree is not None
            else settings.ax_tree
        )
        cfg = replace(settings, gateway=gw_cfg, ax_tree=ax_cfg, gateway_url=target_gw)
        try:
            app = create_ui_app(cfg, virtual_runtime=bool(args.virtual))
        except ValueError as exc:
            print(f"Invalid UI configuration: {exc}", file=sys.stderr)
            return 2
        if sys.stderr.isatty() and not os.environ.get("MYSKY_UI_TOKEN", "").strip():
            # Expose per-process token ONLY on an interactive terminal for standalone browser launch.
            print(
                f"MySky UI token (pass via X-MySky-UI-Token or #token=...): "
                f"{app.state.mysky_ui_token}",
                file=sys.stderr,
                flush=True,
            )
        config = uvicorn.Config(app, host=host, port=args.port, access_log=False)
        log_filter = _install_ui_log_redaction(app.state.mysky_ui_token)
        try:
            uvicorn.Server(config).run()
        finally:
            for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
                logging.getLogger(name).removeFilter(log_filter)
        return 0

    if args.command == "run":
        safety = replace(settings.safety, mode=args.mode or settings.safety.mode)
        dpx = replace(settings.duplex, mode=args.duplex_mode or settings.duplex.mode)
        gw_cfg = settings.gateway
        if (
            args.gateway_url
            and gw_cfg.auth_token
            and not same_gateway_origin(args.gateway_url, settings.gateway_url)
        ):
            gw_cfg = replace(gw_cfg, auth_token="")
        ax_cfg = (
            replace(settings.ax_tree, enabled=bool(args.ax_tree))
            if args.ax_tree is not None
            else settings.ax_tree
        )
        cfg = replace(settings, gateway=gw_cfg, safety=safety, duplex=dpx, ax_tree=ax_cfg)
        runtime = VirtualDesktopRuntime() if args.virtual else LocalDesktopRuntime()
        ctrl = MySkyController(runtime, cfg, confirm_callback=_cli_confirm)
        summary = asyncio.run(ctrl.run_goal(args.goal, gateway_url=args.gateway_url))
        print(
            json.dumps(
                {
                    "goal": summary.goal,
                    "completed": summary.completed,
                    "steps": summary.steps,
                    "reason": summary.reason,
                    "receipts": [r.to_dict() for r in summary.receipts],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if summary.completed else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
