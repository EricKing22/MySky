"""Desktop observation and input execution runtimes."""

from .base import DesktopRuntime, WindowInfo
from .desktop import LocalDesktopRuntime, doctor_checks, register_macos_main_loop
from .macos_ax import (
    AttrResult,
    NormalizedBox,
    extract_macos_ax_tree,
    macos_ax_is_trusted,
    normalize_ax_rect,
    parse_macos_window_identity,
    parse_macos_window_pid,
)
from .virtual import VirtualButton, VirtualDesktopRuntime

__all__ = [
    "AttrResult",
    "DesktopRuntime",
    "LocalDesktopRuntime",
    "NormalizedBox",
    "VirtualButton",
    "VirtualDesktopRuntime",
    "WindowInfo",
    "doctor_checks",
    "extract_macos_ax_tree",
    "macos_ax_is_trusted",
    "normalize_ax_rect",
    "parse_macos_window_identity",
    "parse_macos_window_pid",
    "register_macos_main_loop",
]
