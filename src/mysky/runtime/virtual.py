"""Deterministic headless virtual desktop for repeatable offline & CI E2E testing."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from ..protocol import (
    DEFAULT_AX_MAX_DEPTH,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    truncate_ax_tree,
)
from .base import DesktopRuntime, WindowInfo
from .macos_ax import clean_ax_label, format_ax_line, normalize_ax_rect


@dataclass
class VirtualButton:
    name: str
    x1: int
    y1: int
    x2: int
    y2: int
    color: tuple[int, int, int] = (46, 125, 233)
    clicked_count: int = 0

    def contains(self, px: int, py: int) -> bool:
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


@dataclass
class VirtualDesktopRuntime(DesktopRuntime):
    """Self-contained interactive PIL desktop canvas with verifiable state transitions."""

    width: int = 1280
    height: int = 720
    window_title: str = "MySky Virtual Workspace"
    window_id: str = "virtual-main"
    buttons: list[VirtualButton] = field(default_factory=list)
    typed_text: str = ""
    opened_apps: list[str] = field(default_factory=list)
    hotkeys: list[tuple[str, ...]] = field(default_factory=list)
    annotations: list[tuple[int, int, str]] = field(default_factory=list)
    scroll_total: int = 0
    pointer_px: tuple[int, int] = (640, 360)
    alert_banner: str = ""

    def __post_init__(self) -> None:
        if not self.buttons:
            self.buttons = [
                VirtualButton("CONFIRM", 540, 310, 740, 410, (37, 99, 235)),
                VirtualButton("CANCEL", 980, 40, 1180, 120, (220, 38, 38)),
                VirtualButton("SEARCH", 340, 150, 940, 210, (55, 65, 81)),
            ]

    def screen_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def foreground_window(self) -> WindowInfo:
        return WindowInfo(
            title=self.window_title,
            app_name="VirtualDesktop",
            window_id=self.window_id,
            readable=True,
        )

    def pointer_position(self) -> tuple[int, int]:
        return self.pointer_px

    def capture_ax_tree(
        self,
        frame: FrameRecord,
        *,
        max_nodes: int = 120,
        max_depth: int = DEFAULT_AX_MAX_DEPTH,
        timeout_ms: int = 80,
        max_chars: int = 3200,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> str:
        """Generate a normalized `[0, 1000]` accessibility tree for virtual canvas elements."""
        _ = (max_depth, timeout_ms)
        if not frame.window_stable or not frame.window_readable or max_nodes <= 0 or max_chars <= 0:
            return ""
        if self._is_frame_bundle_protected(
            frame,
            is_protected_title=is_protected_title,
            is_protected_bundle_id=is_protected_bundle_id,
        ):
            return ""
        if is_protected_title is not None:
            for cand in (
                frame.pre_window_app,
                frame.pre_window_owner,
                frame.pre_window_title,
                frame.window_app,
                frame.window_owner,
                frame.window_title,
                self.window_title,
            ):
                if cand and is_protected_title(cand):
                    return ""

        bounds = (0, 0, self.width, self.height)
        lines: list[str] = []

        def _append_elem(
            role: str, raw_label: str, rect: tuple[float, float, float, float]
        ) -> None:
            if len(lines) >= max_nodes:
                return
            box = normalize_ax_rect(rect, bounds)
            if box is None:
                return
            lines.append(
                format_ax_line(
                    len(lines) + 1,
                    role,
                    box,
                    label=clean_ax_label(raw_label),
                )
            )

        if self.alert_banner:
            _append_elem("text", self.alert_banner, (40.0, 46.0, float(self.width - 80), 54.0))
        for btn in self.buttons:
            label = f"{btn.name} ({btn.clicked_count})" if btn.clicked_count else btn.name
            _append_elem(
                "button",
                label,
                (float(btn.x1), float(btn.y1), float(btn.x2 - btn.x1), float(btn.y2 - btn.y1)),
            )
        if self.typed_text:
            _append_elem("text_field", "INPUT", (340.0, 460.0, 600.0, 60.0))

        return truncate_ax_tree("\n".join(lines), max_chars=max_chars)

    def capture_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (18, 24, 38))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, self.width, 36], fill=(30, 41, 59))
        draw.text((16, 12), self.window_title, fill=(226, 232, 240))

        if self.alert_banner:
            draw.rectangle([40, 46, self.width - 40, 100], fill=(185, 28, 28))
            draw.text((60, 66), self.alert_banner, fill=(255, 255, 255))

        for btn in self.buttons:
            fill = (22, 163, 74) if btn.clicked_count > 0 else btn.color
            draw.rectangle(
                [btn.x1, btn.y1, btn.x2, btn.y2], fill=fill, outline=(255, 255, 255), width=2
            )
            label = f"{btn.name} ({btn.clicked_count})" if btn.clicked_count else btn.name
            draw.text((btn.x1 + 14, btn.y1 + 16), label, fill=(255, 255, 255))

        if self.typed_text:
            draw.rectangle(
                [340, 460, 940, 520], fill=(15, 23, 42), outline=(148, 163, 184), width=2
            )
            draw.text((356, 482), f"INPUT: {self.typed_text}", fill=(248, 250, 252))

        for ax, ay, alabel in self.annotations[-5:]:
            draw.ellipse([ax - 12, ay - 12, ax + 12, ay + 12], outline=(250, 204, 21), width=3)
            if alabel:
                draw.text((ax + 16, ay - 8), alabel, fill=(250, 204, 21))

        px, py = self.pointer_px
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 255, 255))
        return img

    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        t0 = time.perf_counter()
        changed = False
        detail = action.kind.value

        if action.kind in {
            ActionKind.CLICK,
            ActionKind.DOUBLE_CLICK,
            ActionKind.RIGHT_CLICK,
            ActionKind.MOVE,
        }:
            assert action.target is not None
            px, py = action.target.to_device_px(self.width, self.height)
            self.pointer_px = (px, py)
            if action.kind is ActionKind.MOVE:
                detail = f"moved to ({px}, {py})"
            else:
                hit = next((b for b in self.buttons if b.contains(px, py)), None)
                if hit is not None:
                    hit.clicked_count += 2 if action.kind is ActionKind.DOUBLE_CLICK else 1
                    changed = True
                    detail = f"{action.kind.value} hit '{hit.name}' at ({px}, {py})"
                else:
                    detail = f"{action.kind.value} at ({px}, {py}) (no button hit)"
        elif action.kind is ActionKind.DRAG:
            assert action.target is not None and action.end_target is not None
            sx, sy = action.target.to_device_px(self.width, self.height)
            ex, ey = action.end_target.to_device_px(self.width, self.height)
            self.pointer_px = (ex, ey)
            changed = True
            detail = f"dragged ({sx}, {sy}) -> ({ex}, {ey})"
        elif action.kind is ActionKind.SCROLL:
            if action.target is not None:
                self.pointer_px = action.target.to_device_px(self.width, self.height)
            self.scroll_total += action.delta_y
            changed = bool(action.delta_x or action.delta_y)
            detail = f"scrolled dx={action.delta_x} dy={action.delta_y}"
        elif action.kind is ActionKind.TYPE_TEXT:
            if action.replace:
                self.typed_text = action.text
                detail = f"replaced with {len(action.text)} chars"
            else:
                self.typed_text += action.text
                detail = f"typed {len(action.text)} chars"
            changed = True
        elif action.kind is ActionKind.HOTKEY:
            self.hotkeys.append(action.keys)
            changed = True
            detail = f"hotkey {'+'.join(action.keys)}"
        elif action.kind is ActionKind.OPEN_APP:
            self.opened_apps.append(action.text)
            self.window_title = f"App: {action.text}"
            changed = True
            detail = f"opened '{action.text}'"
        elif action.kind is ActionKind.ANNOTATE:
            assert action.target is not None
            px, py = action.target.to_device_px(self.width, self.height)
            self.annotations.append((px, py, action.label))
            changed = True
            detail = f"annotated ({px}, {py}) {action.label}"
        elif action.kind is ActionKind.WAIT:
            detail = f"waited {action.duration_ms}ms"
        elif action.kind in {ActionKind.DONE, ActionKind.ASK, ActionKind.NOOP}:
            detail = action.reason or action.kind.value

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionReceipt(
            action_id=action_id,
            ok=True,
            detail=detail,
            latency_ms=elapsed_ms,
            screen_changed=changed,
        )
