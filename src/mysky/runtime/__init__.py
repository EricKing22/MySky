"""Desktop observation and input execution runtimes."""

from .base import DesktopRuntime, WindowInfo
from .desktop import LocalDesktopRuntime, doctor_checks, register_macos_main_loop
from .virtual import VirtualButton, VirtualDesktopRuntime

__all__ = [
    "DesktopRuntime",
    "LocalDesktopRuntime",
    "VirtualButton",
    "VirtualDesktopRuntime",
    "WindowInfo",
    "doctor_checks",
    "register_macos_main_loop",
]
