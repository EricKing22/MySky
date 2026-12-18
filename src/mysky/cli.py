"""Unified CLI entry point for MySky (`mysky gateway|run|demo|doctor`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace

import uvicorn

from . import __version__
from .client import MySkyController
from .config import AppSettings
from .duplex.bench import run_duplex_bench
from .gateway import create_gateway_app
from .protocol import DesktopAction
from .runtime import LocalDesktopRuntime, VirtualDesktopRuntime, doctor_checks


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

    run = sub.add_parser("run", help="Run a desktop goal against a MySky gateway")
    run.add_argument("goal", help="Natural-language desktop goal")
    run.add_argument("--gateway-url", default=None)
    run.add_argument("--mode", choices=["supervised", "guide", "autonomous"], default=None)
    run.add_argument(
        "--virtual", action="store_true", help="Use headless virtual desktop instead of OS display"
    )

    bench = sub.add_parser("duplex-bench", help="Run a synthetic offline full-duplex benchmark")
    bench.add_argument("--profile", choices=["aura_silent", "minicpm_tdm"], default="aura_silent")
    bench.add_argument("--mode", choices=["single", "dual"], default="single")

    sub.add_parser("demo", help="Run a self-contained offline virtual desktop demo")
    sub.add_parser("doctor", help="Inspect OS display and input runtime readiness")
    return parser


async def _run_demo() -> int:
    settings = AppSettings.from_env()
    settings = replace(
        settings,
        model=replace(settings.model, provider="mock"),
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
        report = asyncio.run(run_duplex_bench(profile=args.profile, mode=args.mode))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        ok = (
            report["silent_gate_noop"]
            and report["confirm_clicks"] == 1
            and report["audio_uploads"] == 1
            and report["utterance_cache_entries"] == 1
        )
        return 0 if ok else 1

    if args.command == "gateway":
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
        )
        app = create_gateway_app(replace(settings, gateway=gw, model=mdl, duplex=dpx))
        uvicorn.run(app, host=gw.host, port=gw.port)
        return 0

    if args.command == "run":
        safety = replace(settings.safety, mode=args.mode or settings.safety.mode)
        cfg = replace(settings, safety=safety)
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
