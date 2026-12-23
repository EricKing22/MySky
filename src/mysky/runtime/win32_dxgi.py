"""Zero-dependency Win32 DXGI Desktop Duplication (`IDXGIOutputDuplication`) capture backend.

Features:
- Direct COM vtable bindings against `dxgi.dll` and `d3d11.dll` (zero external wheels).
- GPU-side hardware 2x2 mipmap downsample (`ID3D11DeviceContext::GenerateMips`) before PCIe
  staging readback when `max_width <= native_width // 2` (cutting 4K PCIe transfer 4x from
  33.2 MB to 8.3 MB while preserving crisp anti-aliased text).
- Zero-wait `AcquireNextFrame(0)` frame-epoch caching (`<0.05 ms` on unchanged / cursor-only frames).
- Automatic recovery on `DXGI_ERROR_ACCESS_LOST` / display mode switches.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
import uuid
from typing import Any

from PIL import Image

from .win32_backend import ensure_win32_dpi_awareness, win32_grab_screen, win32_is_available

_CTYPES_ANY: Any = ctypes

_DXGI_ERROR_NOT_FOUND = -2005270526  # 0x887A0002
_DXGI_ERROR_ACCESS_LOST = -2005270490  # 0x887A0026
_DXGI_ERROR_WAIT_TIMEOUT = -2005270489  # 0x887A0027
_DXGI_ERROR_INVALID_CALL = -2005270527  # 0x887A0001
_DXGI_ERROR_DEVICE_REMOVED = -2005270523  # 0x887A0005
_DXGI_ERROR_DEVICE_RESET = -2005270521  # 0x887A0007

_RECOVERABLE_DXGI_ERRORS: frozenset[int] = frozenset(
    {
        _DXGI_ERROR_ACCESS_LOST,
        _DXGI_ERROR_INVALID_CALL,
        _DXGI_ERROR_DEVICE_REMOVED,
        _DXGI_ERROR_DEVICE_RESET,
    }
)

_D3D_DRIVER_TYPE_UNKNOWN = 0
_D3D11_SDK_VERSION = 7
_D3D11_CREATE_DEVICE_BGRA_SUPPORT = 0x20
_D3D_FEATURE_LEVEL_11_0 = 0xB000
_D3D_FEATURE_LEVEL_10_1 = 0xA100
_D3D_FEATURE_LEVEL_10_0 = 0xA000

_DXGI_FORMAT_B8G8R8A8_UNORM = 87
_DXGI_FORMAT_R8G8B8A8_UNORM = 28
_DXGI_MODE_ROTATION_IDENTITY = 1

_D3D11_USAGE_DEFAULT = 0
_D3D11_USAGE_STAGING = 3
_D3D11_BIND_SHADER_RESOURCE = 0x8
_D3D11_BIND_RENDER_TARGET = 0x20
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_RESOURCE_MISC_GENERATE_MIPS = 0x1
_D3D11_MAP_READ = 1


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_uuid_str(cls, text: str) -> _GUID:
        return cls.from_buffer_copy(uuid.UUID(text).bytes_le)


_IID_IDXGIFactory1 = _GUID.from_uuid_str("770aae78-f26f-4dba-a829-253c83d1b387")
_IID_IDXGIOutput1 = _GUID.from_uuid_str("00cddea8-939b-4b83-a340-a685226666cc")
_IID_ID3D11Texture2D = _GUID.from_uuid_str("6f15aaf2-d208-4e89-9ab4-489535d34f9c")


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _DXGI_OUTPUT_DESC(ctypes.Structure):
    _fields_ = [
        ("DeviceName", ctypes.c_wchar * 32),
        ("DesktopCoordinates", _RECT),
        ("AttachedToDesktop", ctypes.c_int32),
        ("Rotation", ctypes.c_uint32),
        ("Monitor", ctypes.c_void_p),
    ]


class _DXGI_OUTDUPL_POINTER_POSITION(ctypes.Structure):
    _fields_ = [
        ("Position", _POINT),
        ("Visible", ctypes.c_int32),
    ]


class _DXGI_OUTDUPL_FRAME_INFO(ctypes.Structure):
    _fields_ = [
        ("LastPresentTime", ctypes.c_int64),
        ("LastMouseUpdateTime", ctypes.c_int64),
        ("AccumulatedFrames", ctypes.c_uint32),
        ("RectsCoalesced", ctypes.c_int32),
        ("ProtectedContentMaskedOut", ctypes.c_int32),
        ("PointerPosition", _DXGI_OUTDUPL_POINTER_POSITION),
        ("TotalMetadataBufferSize", ctypes.c_uint32),
        ("PointerShapeBufferSize", ctypes.c_uint32),
    ]


class _D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint32),
        ("Height", ctypes.c_uint32),
        ("MipLevels", ctypes.c_uint32),
        ("ArraySize", ctypes.c_uint32),
        ("Format", ctypes.c_uint32),
        ("SampleCount", ctypes.c_uint32),
        ("SampleQuality", ctypes.c_uint32),
        ("Usage", ctypes.c_uint32),
        ("BindFlags", ctypes.c_uint32),
        ("CPUAccessFlags", ctypes.c_uint32),
        ("MiscFlags", ctypes.c_uint32),
    ]


class _D3D11_MAPPED_SUBRESOURCE(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", ctypes.c_uint32),
        ("DepthPitch", ctypes.c_uint32),
    ]


def _vtable_fn(obj_ptr: int, slot: int, restype: Any, *argtypes: Any) -> Any:
    vtbl_ptr = ctypes.c_void_p.from_address(obj_ptr).value
    if not vtbl_ptr:
        raise RuntimeError("NULL COM vtable pointer")
    fn_addr = ctypes.c_void_p.from_address(vtbl_ptr + slot * ctypes.sizeof(ctypes.c_void_p)).value
    if not fn_addr:
        raise RuntimeError(f"NULL COM method pointer at slot {slot}")
    proto = _CTYPES_ANY.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(fn_addr)


def _com_release(ptr: int | None) -> None:
    if ptr:
        with contextlib.suppress(Exception):
            _vtable_fn(ptr, 2, ctypes.c_ulong)(ctypes.c_void_p(ptr))


def _com_query_interface(ptr: int, iid: _GUID) -> int:
    out = ctypes.c_void_p()
    fn = _vtable_fn(
        ptr,
        0,
        ctypes.c_long,
        ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_void_p),
    )
    hr = int(fn(ctypes.c_void_p(ptr), ctypes.byref(iid), ctypes.byref(out)))
    if hr < 0 or not out.value:
        raise RuntimeError(f"COM QueryInterface failed (hr=0x{hr & 0xFFFFFFFF:08X})")
    return int(out.value)


def dxgi_is_supported() -> bool:
    if sys.platform != "win32" or not win32_is_available():
        return False
    try:
        _ = _CTYPES_ANY.windll.dxgi
        _ = _CTYPES_ANY.windll.d3d11
        return True
    except Exception:
        return False


class DxgiDesktopDuplicator:
    """Thread-safe persistent DXGI Desktop Duplication session for a 1-indexed monitor."""

    def __init__(self, monitor_index: int = 1) -> None:
        self.monitor_index = max(1, int(monitor_index))
        self._lock = threading.Lock()
        self._device: int | None = None
        self._context: int | None = None
        self._dupl: int | None = None
        # Full-resolution staging texture (used by direct `capture_image()` calls).
        self._staging_full: int | None = None
        self._staging_full_spec: tuple[int, int, int] = (0, 0, 0)
        # GPU 2-level mip texture + SRV + half-res staging texture (used by `grab_for_encode`).
        self._gpu_mip_tex: int | None = None
        self._gpu_mip_srv: int | None = None
        self._staging_half: int | None = None
        self._mip_spec: tuple[int, int, int] = (0, 0, 0)
        self._bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._last_full_image: Image.Image | None = None
        self._last_encode_image: Image.Image | None = None
        self._last_native_size: tuple[int, int] = (0, 0)
        self._frame_epoch: int = 0
        self._cached_digest_epoch: int = -1
        self._cached_digest: str = ""
        self._cached_jpeg_epoch: int = -1
        self._cached_jpeg_key: tuple[int, int] = (0, 0)
        self._cached_jpeg: bytes = b""

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_mip_locked(self) -> None:
        _com_release(self._staging_half)
        self._staging_half = None
        _com_release(self._gpu_mip_srv)
        self._gpu_mip_srv = None
        _com_release(self._gpu_mip_tex)
        self._gpu_mip_tex = None
        self._mip_spec = (0, 0, 0)

    def _close_locked(self) -> None:
        self._close_mip_locked()
        _com_release(self._staging_full)
        self._staging_full = None
        self._staging_full_spec = (0, 0, 0)
        _com_release(self._dupl)
        self._dupl = None
        _com_release(self._context)
        self._context = None
        _com_release(self._device)
        self._device = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._close_locked()

    def _init_session_locked(self) -> None:
        self._close_locked()
        if not dxgi_is_supported():
            raise RuntimeError("DXGI/D3D11 unavailable on this platform")
        ensure_win32_dpi_awareness()

        dxgi_dll = _CTYPES_ANY.windll.dxgi
        d3d11_dll = _CTYPES_ANY.windll.d3d11
        dxgi_dll.CreateDXGIFactory1.argtypes = [
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        dxgi_dll.CreateDXGIFactory1.restype = ctypes.c_long

        factory = ctypes.c_void_p()
        hr = int(
            dxgi_dll.CreateDXGIFactory1(ctypes.byref(_IID_IDXGIFactory1), ctypes.byref(factory))
        )
        if hr < 0 or not factory.value:
            raise RuntimeError(f"CreateDXGIFactory1 failed (hr=0x{hr & 0xFFFFFFFF:08X})")

        found_outputs: list[tuple[bool, int, int, int, int, int, int, int]] = []
        try:
            enum_adapters1 = _vtable_fn(
                int(factory.value),
                12,
                ctypes.c_long,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
            )
            adapter_idx = 0
            while True:
                adapter = ctypes.c_void_p()
                ahr = int(
                    enum_adapters1(factory, ctypes.c_uint(adapter_idx), ctypes.byref(adapter))
                )
                if ahr == _DXGI_ERROR_NOT_FOUND or ahr < 0 or not adapter.value:
                    break
                adapter_idx += 1
                adapter_ptr = int(adapter.value)
                enum_outputs = _vtable_fn(
                    adapter_ptr,
                    7,
                    ctypes.c_long,
                    ctypes.c_uint,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                out_idx = 0
                while True:
                    output = ctypes.c_void_p()
                    ohr = int(
                        enum_outputs(ctypes.c_void_p(adapter_ptr), out_idx, ctypes.byref(output))
                    )
                    if ohr == _DXGI_ERROR_NOT_FOUND or ohr < 0 or not output.value:
                        break
                    out_idx += 1
                    out_ptr = int(output.value)
                    desc = _DXGI_OUTPUT_DESC()
                    get_desc = _vtable_fn(
                        out_ptr, 7, ctypes.c_long, ctypes.POINTER(_DXGI_OUTPUT_DESC)
                    )
                    dhr = int(get_desc(ctypes.c_void_p(out_ptr), ctypes.byref(desc)))
                    rc = desc.DesktopCoordinates
                    w = int(rc.right - rc.left)
                    h = int(rc.bottom - rc.top)
                    if dhr >= 0 and desc.AttachedToDesktop and w > 0 and h > 0:
                        is_primary = rc.left == 0 and rc.top == 0
                        _vtable_fn(adapter_ptr, 1, ctypes.c_ulong)(ctypes.c_void_p(adapter_ptr))
                        found_outputs.append(
                            (
                                is_primary,
                                int(rc.left),
                                int(rc.top),
                                w,
                                h,
                                int(desc.Rotation),
                                adapter_ptr,
                                out_ptr,
                            )
                        )
                    else:
                        _com_release(out_ptr)
                _com_release(adapter_ptr)
        finally:
            _com_release(int(factory.value) if factory.value else None)

        if not found_outputs:
            raise RuntimeError("No attached desktop DXGI outputs found")

        found_outputs.sort(key=lambda item: (0 if item[0] else 1, item[1], item[2]))
        chosen_idx = min(self.monitor_index - 1, len(found_outputs) - 1)
        chosen = found_outputs[chosen_idx]

        for idx, entry in enumerate(found_outputs):
            if idx != chosen_idx:
                _com_release(entry[7])
                _com_release(entry[6])

        _, ox, oy, w, h, rotation, sel_adapter, sel_output = chosen
        if rotation != _DXGI_MODE_ROTATION_IDENTITY:
            _com_release(sel_output)
            _com_release(sel_adapter)
            raise RuntimeError(f"Rotated DXGI output ({rotation}) falls back to GDI/mss")

        try:
            d3d11_dll.D3D11CreateDevice.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            d3d11_dll.D3D11CreateDevice.restype = ctypes.c_long
            levels = (ctypes.c_uint * 3)(
                _D3D_FEATURE_LEVEL_11_0,
                _D3D_FEATURE_LEVEL_10_1,
                _D3D_FEATURE_LEVEL_10_0,
            )
            dev = ctypes.c_void_p()
            ctx = ctypes.c_void_p()
            chosen_level = ctypes.c_uint(0)
            dhr = int(
                d3d11_dll.D3D11CreateDevice(
                    ctypes.c_void_p(sel_adapter),
                    _D3D_DRIVER_TYPE_UNKNOWN,
                    None,
                    _D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    levels,
                    3,
                    _D3D11_SDK_VERSION,
                    ctypes.byref(dev),
                    ctypes.byref(chosen_level),
                    ctypes.byref(ctx),
                )
            )
            if dhr < 0 or not dev.value or not ctx.value:
                raise RuntimeError(f"D3D11CreateDevice failed (hr=0x{dhr & 0xFFFFFFFF:08X})")

            output1 = _com_query_interface(sel_output, _IID_IDXGIOutput1)
            try:
                dup_fn = _vtable_fn(
                    output1,
                    22,
                    ctypes.c_long,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                )
                dupl = ctypes.c_void_p()
                uhr = int(dup_fn(ctypes.c_void_p(output1), dev, ctypes.byref(dupl)))
                if uhr < 0 or not dupl.value:
                    _com_release(int(ctx.value))
                    _com_release(int(dev.value))
                    raise RuntimeError(
                        f"IDXGIOutput1::DuplicateOutput failed (hr=0x{uhr & 0xFFFFFFFF:08X})"
                    )
            finally:
                _com_release(output1)

            self._device = int(dev.value)
            self._context = int(ctx.value)
            self._dupl = int(dupl.value)
            self._bounds = (ox, oy, w, h)
            self._last_native_size = (w, h)
        finally:
            _com_release(sel_output)
            _com_release(sel_adapter)

    def _create_tex2d_locked(self, desc: _D3D11_TEXTURE2D_DESC) -> int:
        assert self._device is not None
        create_tex = _vtable_fn(
            self._device,
            5,
            ctypes.c_long,
            ctypes.POINTER(_D3D11_TEXTURE2D_DESC),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )
        tex = ctypes.c_void_p()
        hr = int(
            create_tex(ctypes.c_void_p(self._device), ctypes.byref(desc), None, ctypes.byref(tex))
        )
        if hr < 0 or not tex.value:
            raise RuntimeError(f"CreateTexture2D failed (hr=0x{hr & 0xFFFFFFFF:08X})")
        return int(tex.value)

    def _ensure_full_staging_locked(self, width: int, height: int, fmt: int) -> int:
        if self._staging_full and self._staging_full_spec == (width, height, fmt):
            return self._staging_full
        _com_release(self._staging_full)
        self._staging_full = self._create_tex2d_locked(
            _D3D11_TEXTURE2D_DESC(
                Width=width,
                Height=height,
                MipLevels=1,
                ArraySize=1,
                Format=fmt,
                SampleCount=1,
                SampleQuality=0,
                Usage=_D3D11_USAGE_STAGING,
                BindFlags=0,
                CPUAccessFlags=_D3D11_CPU_ACCESS_READ,
                MiscFlags=0,
            )
        )
        self._staging_full_spec = (width, height, fmt)
        return self._staging_full

    def _ensure_half_mip_pipeline_locked(
        self, width: int, height: int, fmt: int
    ) -> tuple[int, int, int, int, int]:
        half_w = max(1, width // 2)
        half_h = max(1, height // 2)
        if (
            self._gpu_mip_tex
            and self._gpu_mip_srv
            and self._staging_half
            and self._mip_spec == (width, height, fmt)
        ):
            return (self._gpu_mip_tex, self._gpu_mip_srv, self._staging_half, half_w, half_h)

        self._close_mip_locked()
        assert self._device is not None
        gpu_tex = self._create_tex2d_locked(
            _D3D11_TEXTURE2D_DESC(
                Width=width,
                Height=height,
                MipLevels=2,
                ArraySize=1,
                Format=fmt,
                SampleCount=1,
                SampleQuality=0,
                Usage=_D3D11_USAGE_DEFAULT,
                BindFlags=_D3D11_BIND_SHADER_RESOURCE | _D3D11_BIND_RENDER_TARGET,
                CPUAccessFlags=0,
                MiscFlags=_D3D11_RESOURCE_MISC_GENERATE_MIPS,
            )
        )
        create_srv = _vtable_fn(
            self._device,
            7,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )
        srv = ctypes.c_void_p()
        hr = int(
            create_srv(
                ctypes.c_void_p(self._device), ctypes.c_void_p(gpu_tex), None, ctypes.byref(srv)
            )
        )
        if hr < 0 or not srv.value:
            _com_release(gpu_tex)
            raise RuntimeError(f"CreateShaderResourceView failed (hr=0x{hr & 0xFFFFFFFF:08X})")
        try:
            staging_half = self._create_tex2d_locked(
                _D3D11_TEXTURE2D_DESC(
                    Width=half_w,
                    Height=half_h,
                    MipLevels=1,
                    ArraySize=1,
                    Format=fmt,
                    SampleCount=1,
                    SampleQuality=0,
                    Usage=_D3D11_USAGE_STAGING,
                    BindFlags=0,
                    CPUAccessFlags=_D3D11_CPU_ACCESS_READ,
                    MiscFlags=0,
                )
            )
        except Exception:
            _com_release(int(srv.value))
            _com_release(gpu_tex)
            raise

        self._gpu_mip_tex = gpu_tex
        self._gpu_mip_srv = int(srv.value)
        self._staging_half = staging_half
        self._mip_spec = (width, height, fmt)
        return (self._gpu_mip_tex, self._gpu_mip_srv, self._staging_half, half_w, half_h)

    def _map_texture_to_image_locked(
        self, staging_ptr: int, width: int, height: int, raw_mode: str
    ) -> Image.Image:
        assert self._context is not None
        map_fn = _vtable_fn(
            self._context,
            14,
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.POINTER(_D3D11_MAPPED_SUBRESOURCE),
        )
        unmap_fn = _vtable_fn(self._context, 15, None, ctypes.c_void_p, ctypes.c_uint)
        mapped = _D3D11_MAPPED_SUBRESOURCE()
        hr = int(
            map_fn(
                ctypes.c_void_p(self._context),
                ctypes.c_void_p(staging_ptr),
                0,
                _D3D11_MAP_READ,
                0,
                ctypes.byref(mapped),
            )
        )
        if hr < 0 or not mapped.pData:
            raise RuntimeError(f"ID3D11DeviceContext::Map failed (hr=0x{hr & 0xFFFFFFFF:08X})")
        try:
            pitch = int(mapped.RowPitch)
            view: Any = memoryview(
                (ctypes.c_ubyte * (pitch * height)).from_address(int(mapped.pData))
            )
            return Image.frombuffer("RGB", (width, height), view, "raw", raw_mode, pitch, 1).copy()
        finally:
            unmap_fn(ctypes.c_void_p(self._context), ctypes.c_void_p(staging_ptr), 0)

    def _seed_from_gdi_locked(self) -> tuple[Image.Image, tuple[int, int], int]:
        fallback = win32_grab_screen(self._bounds)
        self._last_native_size = fallback.size
        self._last_full_image = fallback
        self._last_encode_image = fallback
        self._frame_epoch += 1
        return fallback, self._last_native_size, self._frame_epoch

    def _acquire_locked(
        self, *, want_full: bool, max_width: int
    ) -> tuple[Image.Image, tuple[int, int], int]:
        for attempt in range(2):
            if self._dupl is None:
                self._init_session_locked()
            assert self._dupl is not None and self._context is not None
            acquire_fn = _vtable_fn(
                self._dupl,
                8,
                ctypes.c_long,
                ctypes.c_uint,
                ctypes.POINTER(_DXGI_OUTDUPL_FRAME_INFO),
                ctypes.POINTER(ctypes.c_void_p),
            )
            release_frame_fn = _vtable_fn(self._dupl, 14, ctypes.c_long)

            cached_img = self._last_full_image if want_full else self._last_encode_image
            info = _DXGI_OUTDUPL_FRAME_INFO()
            res = ctypes.c_void_p()
            hr = int(
                acquire_fn(
                    ctypes.c_void_p(self._dupl),
                    35 if cached_img is None else 0,
                    ctypes.byref(info),
                    ctypes.byref(res),
                )
            )
            if cached_img is None and hr >= 0 and info.LastPresentTime == 0:
                # Cold attach often yields an initial metadata-only frame before DWM presents pixels.
                if res.value:
                    _com_release(int(res.value))
                    res = ctypes.c_void_p()
                release_frame_fn(ctypes.c_void_p(self._dupl))
                info = _DXGI_OUTDUPL_FRAME_INFO()
                hr = int(
                    acquire_fn(
                        ctypes.c_void_p(self._dupl),
                        35,
                        ctypes.byref(info),
                        ctypes.byref(res),
                    )
                )

            if hr == _DXGI_ERROR_WAIT_TIMEOUT:
                if cached_img is not None:
                    return cached_img, self._last_native_size, self._frame_epoch
                return self._seed_from_gdi_locked()

            if hr in _RECOVERABLE_DXGI_ERRORS and attempt == 0:
                self._close_locked()
                continue
            if hr < 0:
                raise RuntimeError(f"AcquireNextFrame failed (hr=0x{hr & 0xFFFFFFFF:08X})")

            res_ptr = int(res.value) if res.value else 0
            try:
                if info.LastPresentTime == 0:
                    if res_ptr:
                        _com_release(res_ptr)
                        res_ptr = 0
                    release_frame_fn(ctypes.c_void_p(self._dupl))
                    if cached_img is not None:
                        return cached_img, self._last_native_size, self._frame_epoch
                    return self._seed_from_gdi_locked()

                if not res_ptr:
                    release_frame_fn(ctypes.c_void_p(self._dupl))
                    if cached_img is not None:
                        return cached_img, self._last_native_size, self._frame_epoch
                    return self._seed_from_gdi_locked()

                src_tex = _com_query_interface(res_ptr, _IID_ID3D11Texture2D)
                use_half_mip = False
                staging_ptr = 0
                out_w = 0
                out_h = 0
                raw_mode = "BGRX"
                gpu_tex = 0
                gpu_srv = 0
                try:
                    tex_desc = _D3D11_TEXTURE2D_DESC()
                    _vtable_fn(src_tex, 10, None, ctypes.POINTER(_D3D11_TEXTURE2D_DESC))(
                        ctypes.c_void_p(src_tex), ctypes.byref(tex_desc)
                    )
                    nat_w = int(tex_desc.Width)
                    nat_h = int(tex_desc.Height)
                    fmt = int(tex_desc.Format)
                    if fmt == _DXGI_FORMAT_B8G8R8A8_UNORM:
                        raw_mode = "BGRX"
                    elif fmt == _DXGI_FORMAT_R8G8B8A8_UNORM:
                        raw_mode = "RGBX"
                    else:
                        raise RuntimeError(f"Unsupported DXGI desktop format: {fmt}")

                    self._last_native_size = (nat_w, nat_h)
                    use_half_mip = (
                        not want_full and max_width > 0 and nat_w >= max_width * 2 and nat_h >= 4
                    )
                    if use_half_mip:
                        gpu_tex, gpu_srv, staging_ptr, out_w, out_h = (
                            self._ensure_half_mip_pipeline_locked(nat_w, nat_h, fmt)
                        )
                        copy_sub = _vtable_fn(
                            self._context,
                            46,
                            None,
                            ctypes.c_void_p,
                            ctypes.c_uint,
                            ctypes.c_uint,
                            ctypes.c_uint,
                            ctypes.c_uint,
                            ctypes.c_void_p,
                            ctypes.c_uint,
                            ctypes.c_void_p,
                        )
                        copy_sub(
                            ctypes.c_void_p(self._context),
                            ctypes.c_void_p(gpu_tex),
                            0,
                            0,
                            0,
                            0,
                            ctypes.c_void_p(src_tex),
                            0,
                            None,
                        )
                    else:
                        staging_ptr = self._ensure_full_staging_locked(nat_w, nat_h, fmt)
                        out_w, out_h = nat_w, nat_h
                        copy_res = _vtable_fn(
                            self._context, 47, None, ctypes.c_void_p, ctypes.c_void_p
                        )
                        copy_res(
                            ctypes.c_void_p(self._context),
                            ctypes.c_void_p(staging_ptr),
                            ctypes.c_void_p(src_tex),
                        )
                finally:
                    _com_release(src_tex)

                # Release DWM frame lock immediately before GPU mip generation & CPU staging map!
                _com_release(res_ptr)
                res_ptr = 0
                release_frame_fn(ctypes.c_void_p(self._dupl))

                if use_half_mip:
                    _vtable_fn(self._context, 54, None, ctypes.c_void_p)(
                        ctypes.c_void_p(self._context), ctypes.c_void_p(gpu_srv)
                    )
                    copy_sub(
                        ctypes.c_void_p(self._context),
                        ctypes.c_void_p(staging_ptr),
                        0,
                        0,
                        0,
                        0,
                        ctypes.c_void_p(gpu_tex),
                        1,
                        None,
                    )

                img = self._map_texture_to_image_locked(staging_ptr, out_w, out_h, raw_mode)
                self._frame_epoch += 1
                if want_full or not use_half_mip:
                    self._last_full_image = img
                    self._last_encode_image = img
                else:
                    self._last_encode_image = img
                    self._last_full_image = None
                return img, self._last_native_size, self._frame_epoch
            finally:
                if res_ptr:
                    _com_release(res_ptr)

        raise RuntimeError("DXGI Desktop Duplication failed after session recovery")

    def grab(self) -> Image.Image:
        """Capture full native-resolution RGB screenshot."""
        with self._lock:
            img, _, _ = self._acquire_locked(want_full=True, max_width=0)
            return img

    def grab_for_encode(self, *, max_width: int = 1280) -> tuple[Image.Image, tuple[int, int], int]:
        """Capture GPU-pre-downscaled RGB image alongside `(native_w, native_h)` and `frame_epoch`."""
        with self._lock:
            return self._acquire_locked(want_full=False, max_width=max_width)

    def get_cached_digest(self, epoch: int) -> str | None:
        with self._lock:
            return (
                self._cached_digest if (epoch > 0 and self._cached_digest_epoch == epoch) else None
            )

    def set_cached_digest(self, epoch: int, digest: str) -> None:
        with self._lock:
            if epoch > 0:
                self._cached_digest_epoch = epoch
                self._cached_digest = digest

    def get_cached_jpeg(self, epoch: int, max_width: int, quality: int) -> bytes | None:
        with self._lock:
            if (
                epoch > 0
                and self._cached_jpeg_epoch == epoch
                and self._cached_jpeg_key == (max_width, quality)
            ):
                return self._cached_jpeg
            return None

    def set_cached_jpeg(self, epoch: int, max_width: int, quality: int, jpeg_bytes: bytes) -> None:
        with self._lock:
            if epoch > 0:
                self._cached_jpeg_epoch = epoch
                self._cached_jpeg_key = (max_width, quality)
                self._cached_jpeg = jpeg_bytes


_SHARED_DUPLICATORS_LOCK = threading.Lock()
_SHARED_DUPLICATORS: dict[int, DxgiDesktopDuplicator] = {}


def get_shared_dxgi_duplicator(monitor_index: int = 1) -> DxgiDesktopDuplicator:
    """Return the process-wide shared DXGI duplicator for `monitor_index` (DXGI allows 1 per output)."""
    idx = max(1, int(monitor_index))
    with _SHARED_DUPLICATORS_LOCK:
        inst = _SHARED_DUPLICATORS.get(idx)
        if inst is None:
            inst = DxgiDesktopDuplicator(idx)
            _SHARED_DUPLICATORS[idx] = inst
        return inst
