#!/usr/bin/env python3
"""Single-variable A/B benchmark comparing `--no-ax-tree` vs `--ax-tree` in MySky.

Supports two reproducible modes with zero hardcoded hosts, ports, paths, or credentials:
1. `--mode single-turn` (default, safest on live macOS): captures one verified frame +
   AX tree, runs the configured OpenAI-compatible planner twice on the exact same screenshot
   (baseline without AX tree vs with AX tree), and reports AX extraction latency, prompt
   delta chars / estimated tokens, VLM latency, and optional localization error against
   `--target-xy X,Y`. Zero OS input events are dispatched.
2. `--mode e2e`: spins up an ephemeral loopback gateway (`127.0.0.1:0`) and runs closed-loop
   `MySkyController` trajectories under both conditions (`--no-ax-tree` vs `--ax-tree`),
   reporting steps, completion rate, AX extraction latency, prompt delta, and localization error.

Pass `--virtual` to run an offline deterministic multi-target virtual desktop benchmark
(compatible with both `--provider openai_compat` and `--provider mock`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import pathlib
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import uvicorn

from mysky.client import MySkyController
from mysky.config import AppSettings, SafetyMode
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, FrameRecord, NormCoord
from mysky.providers import (
    OpenAICompatPlanner,
    PlannerResult,
    ScriptedPlanner,
    TurnContext,
    VisionPlanner,
)
from mysky.runtime import DesktopRuntime, LocalDesktopRuntime, VirtualDesktopRuntime
from mysky.safety import SafetyGuard


@dataclass(frozen=True)
class ArmResult:
    task: str
    arm: str
    completed: bool
    steps: int
    reason: str
    ax_extract_ms: float
    ax_chars: int
    ax_lines: int
    prompt_chars: int
    prompt_delta_chars: int
    est_delta_tokens: int
    vlm_ms: float
    first_action: str
    loc_error: float | None


def _prompt_text_chars(planner: OpenAICompatPlanner, ctx: TurnContext) -> int:
    body = planner.build_request_body(ctx)
    sys_txt = str(body["messages"][0]["content"])
    user_txt = str(body["messages"][1]["content"][0]["text"])
    return len(sys_txt) + len(user_txt)


_TARGETED_POINTER_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.DRAG,
        ActionKind.ANNOTATE,
    }
)


def _single_turn_hit(act: DesktopAction, target_xy: tuple[int, int] | None) -> bool:
    """Score one single-turn proposal strictly: targeted tasks require a coordinate hit."""
    if target_xy is not None:
        if act.kind not in _TARGETED_POINTER_ACTIONS or act.target is None:
            return False
        err = _action_loc_error(act, target_xy)
        return err is not None and err <= 60.0
    return act.kind not in {ActionKind.NOOP, ActionKind.WAIT, ActionKind.ASK}


def _action_loc_error(
    action: DesktopAction | None, target_xy: tuple[int, int] | None
) -> float | None:
    if action is None or action.target is None or target_xy is None:
        return None
    return round(math.hypot(action.target.x - target_xy[0], action.target.y - target_xy[1]), 2)


def _format_action_brief(action: DesktopAction | None) -> str:
    if action is None:
        return "-"
    if action.target is not None:
        return f"{action.kind.value}({action.target.x},{action.target.y})"
    return action.kind.value


def _measure_ax_extraction(
    runtime: DesktopRuntime,
    frame: FrameRecord,
    settings: AppSettings,
    guard: SafetyGuard,
    *,
    samples: int,
) -> tuple[str, float]:
    times_ms: list[float] = []
    ax_tree = ""
    for _ in range(max(1, samples)):
        t0 = time.perf_counter()
        ax_tree = runtime.capture_ax_tree(
            frame,
            max_nodes=settings.ax_tree.max_nodes,
            max_depth=settings.ax_tree.max_depth,
            timeout_ms=settings.ax_tree.timeout_ms,
            max_chars=settings.ax_tree.max_chars,
            is_protected_title=guard.is_protected_window,
            is_protected_bundle_id=guard.is_protected_bundle_id,
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return ax_tree, round(statistics.median(times_ms), 2)


def _parse_target_xy(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected --target-xy X,Y in [0,1000], got {raw!r}")
    coord = NormCoord.from_raw(parts[0], parts[1])
    return (coord.x, coord.y)


class _MeasuredPlanner(VisionPlanner):
    """Wraps a `VisionPlanner` to record per-turn latency, first action, and prompt char delta."""

    def __init__(self, inner: VisionPlanner, prompt_meter: OpenAICompatPlanner) -> None:
        self._inner = inner
        self._meter = prompt_meter
        self.model_name = inner.model_name
        self.latencies_ms: list[float] = []
        self.prompt_chars: list[int] = []
        self.prompt_deltas: list[int] = []
        self.ax_chars: list[int] = []
        self.ax_lines: list[int] = []
        self.actions: list[DesktopAction] = []

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        base_ctx = replace(ctx, frame=replace(ctx.frame, ax_tree=""))
        base_chars = _prompt_text_chars(self._meter, base_ctx)
        actual_chars = _prompt_text_chars(self._meter, ctx)
        self.prompt_chars.append(actual_chars)
        self.prompt_deltas.append(actual_chars - base_chars)
        ax_txt = (ctx.frame.ax_tree or "").strip()
        self.ax_chars.append(len(ax_txt))
        self.ax_lines.append(len(ax_txt.splitlines()) if ax_txt else 0)
        res = await self._inner.plan(ctx)
        self.latencies_ms.append(res.latency_ms)
        self.actions.append(res.action)
        return res

    async def close(self) -> None:
        await self._inner.close()


class _TimedAxRuntimeWrapper:
    """Transparent proxy measuring `capture_ax_tree` latency during closed-loop E2E runs."""

    def __init__(self, inner: DesktopRuntime) -> None:
        self._inner = inner
        self.ax_times_ms: list[float] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def capture_ax_tree(self, frame: FrameRecord, **kwargs: Any) -> str:
        t0 = time.perf_counter()
        out = self._inner.capture_ax_tree(frame, **kwargs)
        self.ax_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return out


async def _run_single_turn_ab(
    *,
    task_name: str,
    goal: str,
    runtime: DesktopRuntime,
    settings: AppSettings,
    target_xy: tuple[int, int] | None,
    ax_samples: int,
    use_mock: bool,
) -> list[ArmResult]:
    guard = SafetyGuard(settings.safety)
    frame = runtime.capture_frame(1)
    if not frame.window_stable or not frame.window_readable:
        raise RuntimeError("Foreground window was unstable or unreadable during capture")
    for cand in (frame.window_app, frame.window_owner, frame.window_title):
        if cand and guard.is_protected_window(cand):
            raise RuntimeError("Refusing to benchmark while a protected window is in foreground")

    ax_tree, ax_ms = _measure_ax_extraction(runtime, frame, settings, guard, samples=ax_samples)
    platform_os = str(getattr(runtime, "system", "") or platform.system()).lower()
    meter = OpenAICompatPlanner(settings.model)
    planner: VisionPlanner
    if use_mock:
        gt = target_xy or (500, 500)
        planner = ScriptedPlanner(
            [DesktopAction(kind=ActionKind.CLICK, target=NormCoord(gt[0], gt[1]), label=task_name)]
        )
    else:
        planner = meter

    ctx_no_ax = TurnContext(
        session_id="bench-ab",
        revision=1,
        step=1,
        goal=goal,
        frame=replace(frame, ax_tree=""),
        platform_os=platform_os,
    )
    ctx_ax = replace(ctx_no_ax, frame=replace(frame, ax_tree=ax_tree))
    base_chars = _prompt_text_chars(meter, ctx_no_ax)
    ax_prompt_chars = _prompt_text_chars(meter, ctx_ax)
    delta_chars = ax_prompt_chars - base_chars

    try:
        res_no_ax = await planner.plan(ctx_no_ax)
        res_ax = await planner.plan(ctx_ax)
    finally:
        await planner.close()
        if planner is not meter:
            await meter.close()

    return [
        ArmResult(
            task=task_name,
            arm="no_ax_tree",
            completed=_single_turn_hit(res_no_ax.action, target_xy),
            steps=1,
            reason=res_no_ax.action.kind.value,
            ax_extract_ms=0.0,
            ax_chars=0,
            ax_lines=0,
            prompt_chars=base_chars,
            prompt_delta_chars=0,
            est_delta_tokens=0,
            vlm_ms=round(res_no_ax.latency_ms, 1),
            first_action=_format_action_brief(res_no_ax.action),
            loc_error=_action_loc_error(res_no_ax.action, target_xy),
        ),
        ArmResult(
            task=task_name,
            arm="ax_tree",
            completed=_single_turn_hit(res_ax.action, target_xy),
            steps=1,
            reason=res_ax.action.kind.value,
            ax_extract_ms=ax_ms,
            ax_chars=len(ax_tree),
            ax_lines=len(ax_tree.splitlines()) if ax_tree else 0,
            prompt_chars=ax_prompt_chars,
            prompt_delta_chars=delta_chars,
            est_delta_tokens=math.ceil(delta_chars / 4) if delta_chars > 0 else 0,
            vlm_ms=round(res_ax.latency_ms, 1),
            first_action=_format_action_brief(res_ax.action),
            loc_error=_action_loc_error(res_ax.action, target_xy),
        ),
    ]


async def _run_e2e_arm(
    *,
    task_name: str,
    goal: str,
    arm_name: str,
    ax_enabled: bool,
    runtime_factory: Any,
    settings: AppSettings,
    target_xy: tuple[int, int] | None,
    use_mock: bool,
    expected_button_name: str | None = None,
    planner_override: VisionPlanner | None = None,
) -> ArmResult:
    arm_cfg = replace(settings, ax_tree=replace(settings.ax_tree, enabled=ax_enabled))
    meter = OpenAICompatPlanner(arm_cfg.model)
    inner: VisionPlanner
    if planner_override is not None:
        inner = planner_override
    elif use_mock:
        gt = target_xy or (500, 500)
        inner = ScriptedPlanner(
            [
                DesktopAction(
                    kind=ActionKind.CLICK, target=NormCoord(gt[0], gt[1]), label=task_name
                ),
                DesktopAction(kind=ActionKind.DONE, reason="verified"),
            ]
        )
    else:
        inner = OpenAICompatPlanner(arm_cfg.model)
    measured = _MeasuredPlanner(inner, meter)
    app = create_gateway_app(arm_cfg, planner=measured)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    srv_task = asyncio.create_task(server.serve())
    while not server.started:
        if srv_task.done():
            srv_task.result()
            raise RuntimeError("Benchmark gateway server exited before startup")
        await asyncio.sleep(0.02)
    raw_rt = runtime_factory()
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        rt_wrapped = _TimedAxRuntimeWrapper(raw_rt)
        ctrl = MySkyController(rt_wrapped, arm_cfg)  # type: ignore[arg-type]
        summary = await ctrl.run_goal(goal, gateway_url=f"ws://127.0.0.1:{port}/ws/session")
    finally:
        server.should_exit = True
        await srv_task
        await meter.close()

    button_hit = True
    if expected_button_name is not None and isinstance(raw_rt, VirtualDesktopRuntime):
        target_btn = next((b for b in raw_rt.buttons if b.name == expected_button_name), None)
        button_hit = target_btn is not None and target_btn.clicked_count >= 1
    completed = bool(summary.completed and button_hit)
    reason = (
        f"target_not_clicked:{expected_button_name}"
        if summary.completed and not button_hit
        else summary.reason
    )

    first_action = measured.actions[0] if measured.actions else None
    delta_chars = round(statistics.mean(measured.prompt_deltas)) if measured.prompt_deltas else 0
    return ArmResult(
        task=task_name,
        arm=arm_name,
        completed=completed,
        steps=summary.steps,
        reason=reason,
        ax_extract_ms=round(statistics.mean(rt_wrapped.ax_times_ms), 2)
        if rt_wrapped.ax_times_ms
        else 0.0,
        ax_chars=round(statistics.mean(measured.ax_chars)) if measured.ax_chars else 0,
        ax_lines=round(statistics.mean(measured.ax_lines)) if measured.ax_lines else 0,
        prompt_chars=round(statistics.mean(measured.prompt_chars)) if measured.prompt_chars else 0,
        prompt_delta_chars=delta_chars,
        est_delta_tokens=math.ceil(delta_chars / 4) if delta_chars > 0 else 0,
        vlm_ms=round(statistics.mean(measured.latencies_ms), 1) if measured.latencies_ms else 0.0,
        first_action=_format_action_brief(first_action),
        loc_error=_action_loc_error(first_action, target_xy),
    )


def _virtual_tasks() -> list[tuple[str, str, tuple[int, int]]]:
    rt = VirtualDesktopRuntime()
    tasks: list[tuple[str, str, tuple[int, int]]] = []
    for btn in rt.buttons:
        cx, cy = btn.center
        nx = round(cx * 1000 / rt.width)
        ny = round(cy * 1000 / rt.height)
        tasks.append((btn.name, f"Click the {btn.name} button", (nx, ny)))
    return tasks


def _render_markdown_table(results: list[ArmResult]) -> str:
    headers = [
        "Task",
        "Arm",
        "OK",
        "Steps",
        "AX ms",
        "AX chars/lines",
        "+Prompt chars (~tok)",
        "VLM ms",
        "Loc Err",
        "First Action",
    ]
    rows = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in results:
        loc_str = f"{r.loc_error:.1f}" if r.loc_error is not None else "-"
        rows.append(
            f"| {r.task} | `{r.arm}` | {'PASS' if r.completed else 'FAIL'} | {r.steps} | "
            f"{r.ax_extract_ms:.2f} | {r.ax_chars}/{r.ax_lines} | "
            f"+{r.prompt_delta_chars} (~{r.est_delta_tokens}) | {r.vlm_ms:.1f} | "
            f"{loc_str} | `{r.first_action}` |"
        )

    summary_lines = ["\n### Aggregate Summary"]
    for arm in ("no_ax_tree", "ax_tree"):
        subset = [r for r in results if r.arm == arm]
        if not subset:
            continue
        ok_rate = 100.0 * sum(1 for r in subset if r.completed) / len(subset)
        avg_steps = statistics.mean(r.steps for r in subset)
        avg_ax_ms = statistics.mean(r.ax_extract_ms for r in subset)
        avg_delta = statistics.mean(r.prompt_delta_chars for r in subset)
        avg_tok = statistics.mean(r.est_delta_tokens for r in subset)
        errs = [r.loc_error for r in subset if r.loc_error is not None]
        err_part = f", mean loc err={statistics.mean(errs):.2f}" if errs else ""
        summary_lines.append(
            f"- `{arm}`: success={ok_rate:.1f}% ({sum(r.completed for r in subset)}/{len(subset)}), "
            f"mean steps={avg_steps:.2f}, mean AX={avg_ax_ms:.2f}ms, "
            f"mean +chars={avg_delta:.0f} (~{avg_tok:.0f} tok){err_part}"
        )
    return "\n".join(rows + summary_lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-variable A/B benchmark for MySky accessibility tree context"
    )
    parser.add_argument(
        "--mode",
        choices=["single-turn", "e2e"],
        default="single-turn",
        help="single-turn (zero physical clicks, same-frame A/B) or e2e (closed-loop controller)",
    )
    parser.add_argument(
        "--virtual",
        action="store_true",
        help="Benchmark on VirtualDesktopRuntime across CONFIRM/CANCEL/SEARCH targets",
    )
    parser.add_argument(
        "--goal",
        default="Click the primary action button in the foreground window",
        help="Goal prompt for live desktop mode (ignored in --virtual multi-task suite)",
    )
    parser.add_argument(
        "--target-xy",
        default=None,
        help="Optional ground-truth normalized target coordinate 'X,Y' in [0,1000] for loc error",
    )
    parser.add_argument("--provider", choices=["openai_compat", "mock"], default=None)
    parser.add_argument("--model-base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--safety-mode",
        choices=["supervised", "guide", "autonomous"],
        default=None,
        help="Safety mode for e2e runs (defaults to autonomous on --virtual, guide on live)",
    )
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--ax-samples", type=int, default=3)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    return parser


async def _run(args: argparse.Namespace) -> int:
    settings = AppSettings.from_env()
    provider = args.provider or settings.model.provider
    default_safety: SafetyMode = "autonomous" if args.virtual else "guide"
    safety_mode: SafetyMode = args.safety_mode or default_safety
    settings = replace(
        settings,
        model=replace(
            settings.model,
            provider=provider,
            base_url=args.model_base_url or settings.model.base_url,
            model=args.model or settings.model.model,
        ),
        safety=replace(settings.safety, mode=safety_mode, max_steps=max(1, args.max_steps)),
    )
    use_mock = provider == "mock"
    results: list[ArmResult] = []

    if args.virtual:
        for task_name, goal, gt_xy in _virtual_tasks():
            if args.mode == "single-turn":
                results.extend(
                    await _run_single_turn_ab(
                        task_name=task_name,
                        goal=goal,
                        runtime=VirtualDesktopRuntime(),
                        settings=settings,
                        target_xy=gt_xy,
                        ax_samples=args.ax_samples,
                        use_mock=use_mock,
                    )
                )
            else:
                for arm_name, enabled in (("no_ax_tree", False), ("ax_tree", True)):
                    results.append(
                        await _run_e2e_arm(
                            task_name=task_name,
                            goal=goal,
                            arm_name=arm_name,
                            ax_enabled=enabled,
                            runtime_factory=VirtualDesktopRuntime,
                            settings=settings,
                            target_xy=gt_xy,
                            use_mock=use_mock,
                            expected_button_name=task_name,
                        )
                    )
    else:
        target_xy = _parse_target_xy(args.target_xy)
        if args.mode == "single-turn":
            results.extend(
                await _run_single_turn_ab(
                    task_name="live",
                    goal=args.goal,
                    runtime=LocalDesktopRuntime(),
                    settings=settings,
                    target_xy=target_xy,
                    ax_samples=args.ax_samples,
                    use_mock=use_mock,
                )
            )
        else:
            for arm_name, enabled in (("no_ax_tree", False), ("ax_tree", True)):
                results.append(
                    await _run_e2e_arm(
                        task_name="live",
                        goal=args.goal,
                        arm_name=arm_name,
                        ax_enabled=enabled,
                        runtime_factory=LocalDesktopRuntime,
                        settings=settings,
                        target_xy=target_xy,
                        use_mock=use_mock,
                    )
                )

    print(_render_markdown_table(results))
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except Exception as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
