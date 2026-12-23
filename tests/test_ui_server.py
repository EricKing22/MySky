"""Comprehensive tests for MySky local UI daemon security, lifecycle, confirmations, and audio relay."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from mysky.audio import MockASRBackend
from mysky.config import AppSettings
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.providers import ScriptedPlanner
from mysky.runtime import VirtualDesktopRuntime
from mysky.safety import SafetyGuard
from mysky.ui_server import (
    UI_TOKEN_HEADER,
    WS_SUBPROTOCOL,
    WS_TICKET_PREFIX,
    UiSettings,
    UiSettingsPatch,
    UiSettingsStore,
    _PendingConfirm,
    create_ui_app,
    derive_gateway_audio_ws,
    derive_gateway_http_health,
    parse_gateway_url,
)


def _auth_headers(app: Any, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {UI_TOKEN_HEADER: app.state.mysky_ui_token}
    if extra:
        headers.update(extra)
    return headers


def test_gateway_url_derivation_and_validation() -> None:
    assert (
        derive_gateway_http_health("ws://127.0.0.1:8000/ws/session")
        == "http://127.0.0.1:8000/healthz"
    )
    assert (
        derive_gateway_audio_ws("ws://127.0.0.1:8000/ws/session") == "ws://127.0.0.1:8000/ws/audio"
    )
    assert (
        derive_gateway_http_health("wss://gpu.example.com/proxy/ws/session")
        == "https://gpu.example.com/proxy/healthz"
    )
    assert (
        derive_gateway_audio_ws("wss://gpu.example.com/proxy/ws/session")
        == "wss://gpu.example.com/proxy/ws/audio"
    )
    with pytest.raises(ValueError, match="embedded credentials"):
        parse_gateway_url("wss://user:pass@gpu.example.com/ws/session")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?token=secret123")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?api_key=abc")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?api-key=abc")
    with pytest.raises(ValueError, match="Unsupported gateway URL scheme"):
        parse_gateway_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="Gateway URL is malformed"):
        parse_gateway_url("ws://[")


def test_empty_explicit_ui_token_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path, ui_token="")
    with pytest.raises(ValueError, match="non-empty"):
        create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path, ui_token="   ")


def test_ui_security_boundary_blocks_unauthenticated_and_cross_origin(
    tmp_path: pathlib.Path,
) -> None:
    cfg = replace(
        AppSettings(),
        gateway=replace(AppSettings().gateway, auth_token="secret-gw-token"),
    )
    app = create_ui_app(cfg, virtual_runtime=True, state_dir=tmp_path / "sec_state")
    with TestClient(app) as client:
        # Missing UI token is rejected with 401 on all /api/* endpoints.
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/settings").status_code == 401
        assert client.post("/api/stop").status_code == 401

        # Untrusted cross-origin requests are rejected with 403 and emit NO CORS wildcard header.
        evil_hdr = {"Origin": "https://evil.invalid", UI_TOKEN_HEADER: app.state.mysky_ui_token}
        r_evil = client.get("/api/settings", headers=evil_hdr)
        assert r_evil.status_code == 403
        assert r_evil.headers.get("access-control-allow-origin") is None

        # Non-loopback Host header (DNS rebinding) is rejected with 403.
        r_host = client.get(
            "/api/settings",
            headers={"Host": "evil.invalid", UI_TOKEN_HEADER: app.state.mysky_ui_token},
        )
        assert r_host.status_code == 403

        # Same-host HTTPS Origin against HTTP loopback daemon is rejected with 403.
        r_scheme = client.get(
            "/api/settings",
            headers={
                "Host": "127.0.0.1:8000",
                "Origin": "https://127.0.0.1:8000",
                UI_TOKEN_HEADER: app.state.mysky_ui_token,
            },
        )
        assert r_scheme.status_code == 403

        # Unauthenticated, query-token, or untrusted-origin WebSocket handshakes fail before accept.
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/hud"):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(f"/ws/hud?token={app.state.mysky_ui_token}"),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                headers={
                    "Origin": "https://evil.invalid",
                    UI_TOKEN_HEADER: app.state.mysky_ui_token,
                },
            ),
        ):
            pass
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/hud-audio"):
            pass

        # Single-use, scope-bound WS ticket works once for its own scope and rejects reuse/wrong scope.
        t_wrong = client.post("/api/ws-ticket", headers=_auth_headers(app), json={"scope": "hud"})
        assert t_wrong.status_code == 200
        wrong_ticket = t_wrong.json()["ticket"]
        # Wrong scope fails and invalidates the single-use ticket
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud-audio",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{wrong_ticket}"],
            ),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{wrong_ticket}"],
            ),
        ):
            pass

        t_resp = client.post("/api/ws-ticket", headers=_auth_headers(app), json={"scope": "hud"})
        assert t_resp.status_code == 200
        hud_ticket = t_resp.json()["ticket"]
        # Right scope succeeds once
        with client.websocket_connect(
            "/ws/hud",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{hud_ticket}"],
        ) as ws_ok:
            assert ws_ok.receive_json()["type"] == "snapshot"
        # Reuse fails
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{hud_ticket}"],
            ),
        ):
            pass

        # Authenticated same-origin requests succeed and never leak tokens.
        ok = client.get("/api/settings", headers=_auth_headers(app))
        assert ok.status_code == 200
        assert "secret-gw-token" not in ok.text
        assert ok.headers.get("access-control-allow-origin") is None
        health = client.get("/api/health", headers=_auth_headers(app))
        assert health.status_code == 200
        assert health.json()["service"] == "mysky-ui"
        assert health.json()["runtime"] == "virtual"


def test_settings_persistence_permissions_origin_token_isolation_and_cross_instance_lock(
    tmp_path: pathlib.Path,
) -> None:
    old_umask = os.umask(0o022)
    try:
        state_dir = tmp_path / "state"
        env_token = "env-default-bearer-token"
        cfg = replace(
            AppSettings(),
            gateway=replace(AppSettings().gateway, auth_token=env_token),
            gateway_url="wss://first.invalid/ws/session",
        )
        app = create_ui_app(cfg, virtual_runtime=True, state_dir=state_dir)
        store: UiSettingsStore = app.state.mysky_ui_store

        with TestClient(app) as client:
            # PUT without expected_revision is rejected with 409.
            no_rev = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"work_mode": "step"},
            )
            assert no_rev.status_code == 409

            # Valid revision update persists with 0o700 dir / 0o600 file and does NOT write env token.
            upd = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 1, "work_mode": "step", "record_session": True},
            )
            assert upd.status_code == 200
            assert upd.json()["revision"] == 2
            if sys.platform != "win32":
                assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
                assert stat.S_IMODE(store.file_path.stat().st_mode) == 0o600
            assert env_token not in store.file_path.read_text(encoding="utf-8")

            # Stale revision returns 409 with latest current settings.
            stale = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 1, "max_steps": 5},
            )
            assert stale.status_code == 409
            assert stale.json()["current"]["revision"] == 2

            # Changing gateway origin without providing a new token clears stored token.
            switched = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 2, "gateway_url": "wss://second.invalid/ws/session"},
            )
            assert switched.status_code == 200
            assert switched.json()["has_auth_token"] is False

            # Supplying a token without binding gateway_url/expected_gateway_url is rejected with 409.
            unbound_tok = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 3, "gateway_auth_token": "tok-unbound"},
            )
            assert unbound_tok.status_code == 409
            assert unbound_tok.json()["code"] == "gateway_origin_required"
            assert store.get().gateway_auth_token == ""

            # Supplying a token with mismatched expected_gateway_url is rejected with 409.
            wrong_origin = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={
                    "expected_revision": 3,
                    "gateway_auth_token": "tok-for-first",
                    "expected_gateway_url": "wss://first.invalid/ws/session",
                },
            )
            assert wrong_origin.status_code == 409
            assert wrong_origin.json()["code"] == "gateway_origin_mismatch"
            assert store.get().gateway_auth_token == ""

        # Reloading store keeps the cleared token cleared even though cfg still has env_token.
        store_reloaded = UiSettingsStore(state_dir, UiSettings.from_app_settings(cfg))
        assert store_reloaded.get().gateway_url == "wss://second.invalid/ws/session"
        assert store_reloaded.get().gateway_auth_token == ""

        # Explicit clear persists across reload on same origin too.
        state_dir2 = tmp_path / "state_clear"
        s_clear = UiSettingsStore(state_dir2, UiSettings.from_app_settings(cfg))
        s_clear.update(UiSettingsPatch(expected_revision=1, clear_auth_token=True))
        s_clear2 = UiSettingsStore(state_dir2, UiSettings.from_app_settings(cfg))
        assert s_clear2.get().gateway_auth_token == ""

        # Write failure keeps in-memory state identical to disk.
        rev_before = store_reloaded.get().revision
        with (
            patch.object(store_reloaded, "_persist_locked", side_effect=OSError("disk full")),
            pytest.raises(OSError),
        ):
            store_reloaded.update(UiSettingsPatch(expected_revision=rev_before, max_steps=7))
        assert store_reloaded.get().revision == rev_before
        assert (
            json.loads(store_reloaded.file_path.read_text(encoding="utf-8"))["revision"]
            == rev_before
        )

        # Cross-instance concurrent updates on same base revision reject the second writer,
        # and reads from inst_b reflect inst_a's disk update immediately.
        shared_dir = tmp_path / "shared_lock"
        inst_a = UiSettingsStore(shared_dir, UiSettings())
        inst_b = UiSettingsStore(shared_dir, UiSettings())
        inst_a.update(UiSettingsPatch(expected_revision=1, max_steps=5))
        assert inst_b.get().revision == 2
        assert inst_b.get().max_steps == 5
        with pytest.raises(ValueError, match="stale_revision"):
            inst_b.update(UiSettingsPatch(expected_revision=1, voice_tts=True))
        assert UiSettingsStore(shared_dir, UiSettings()).get().max_steps == 5

        # Concurrent threads in same process also enforce optimistic concurrency.
        def _race(_: int) -> str:
            try:
                return str(
                    inst_a.update(UiSettingsPatch(expected_revision=2, max_steps=9)).revision
                )
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(2) as pool:
            results = sorted(pool.map(_race, range(2)))
        assert results == ["3", "stale_revision"]

        # Corrupt / out-of-range disk state recovers safely and drops disk token if URL was corrupt.
        bad_dir = tmp_path / "corrupt"
        bad_dir.mkdir()
        (bad_dir / "ui_settings.json").write_text(
            json.dumps(
                {
                    "gateway_url": "file:///etc/passwd",
                    "gateway_auth_token": "leaked-for-bad-url",
                    "max_fps": "fast",
                    "max_steps": 0,
                    "work_mode": "step",
                }
            ),
            encoding="utf-8",
        )
        recovered = UiSettingsStore(bad_dir, UiSettings()).get()
        assert recovered.work_mode == "step"
        assert recovered.max_fps == 4.0
        assert recovered.max_steps == 20
        assert recovered.gateway_auth_token == ""
    finally:
        os.umask(old_umask)


@pytest.mark.asyncio
async def test_gateway_probe_origin_bound_token_and_no_exfiltration(
    tmp_path: pathlib.Path,
) -> None:
    cfg = replace(
        AppSettings(),
        gateway=replace(AppSettings().gateway, auth_token="probe-secret-token"),
        gateway_url="wss://first.invalid/ws/session",
    )
    app = create_ui_app(cfg, virtual_runtime=True, state_dir=tmp_path / "probe")
    observed: list[tuple[str, str, bool]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        observed.append((req.url.scheme, req.url.host, "authorization" in req.headers))
        return httpx.Response(200, json={"ok": True, "protocol": "mysky.v1"})

    orig_async_client = httpx.AsyncClient

    def _mock_client(**kwargs: Any) -> httpx.AsyncClient:
        assert kwargs.get("follow_redirects") is False
        return orig_async_client(**kwargs, transport=httpx.MockTransport(_handler), trust_env=False)

    with patch("mysky.ui_server.httpx.AsyncClient", _mock_client), TestClient(app) as client:
        # Same normalized origin & TLS level attaches stored token.
        r1 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://first.invalid/ws/session"},
        )
        assert r1.status_code == 200 and r1.json()["ok"] is True

        # Different host does NOT attach stored token.
        r2 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://second.invalid/ws/session"},
        )
        assert r2.status_code == 200 and r2.json()["ok"] is True

        # TLS downgrade on same host does NOT attach stored wss token.
        r3 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "ws://first.invalid/ws/session"},
        )
        assert r3.status_code == 200 and r3.json()["ok"] is True

        # Embedded credentials are rejected with 400.
        r4 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://u:p@first.invalid/ws/session"},
        )
        assert r4.status_code == 400

    assert observed == [
        ("https", "first.invalid", True),
        ("https", "second.invalid", False),
        ("http", "first.invalid", False),
    ]


def test_confirm_strict_types_exact_id_and_single_shot(tmp_path: pathlib.Path) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "cfm")
    hub = app.state.mysky_ui_hub
    hub._run_id = 7

    # Empty ID, string "false", mismatched ID, and duplicate reply after deny must all be rejected.
    for mode in ("empty_id", "string_false", "mismatch", "duplicate_after_deny"):
        p = _PendingConfirm(request_id="cfm-123", run_id=7, describe="hotkey cmd+q", reason="risky")
        hub._pending_confirm = p
        if mode == "duplicate_after_deny":
            assert hub.resolve_confirm("cfm-123", False) is True
            assert p.approved is False
            assert hub.resolve_confirm("cfm-123", True) is False
            assert p.approved is False
        elif mode == "empty_id":
            assert hub.resolve_confirm("", True) is False
            assert p.approved is False
        elif mode == "string_false":
            assert hub.resolve_confirm("cfm-123", "false") is False
            assert p.approved is False
        elif mode == "mismatch":
            assert hub.resolve_confirm("cfm-other", True) is False
            assert p.approved is False
        hub._pending_confirm = None


@pytest.mark.asyncio
async def test_ui_lifecycle_stop_supersede_and_disconnect_prevent_stale_clicks(
    tmp_path: pathlib.Path,
) -> None:
    class _PauseGate:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def send_json(self, msg: dict[str, Any]) -> None:
            if (
                msg.get("type") == "status"
                and msg.get("status", {}).get("state") == "running"
                and not self.entered.is_set()
            ):
                self.entered.set()
                await asyncio.wait_for(self.release.wait(), timeout=4.0)

    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]
    base_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")

    try:
        for mode, expected_clicks in (
            ("control", [1]),
            ("stop", [0]),
            ("supersede", [0, 1]),
            ("disconnect", [0]),
        ):
            created: list[VirtualDesktopRuntime] = []

            def _factory(
                bucket: list[VirtualDesktopRuntime] = created,
            ) -> VirtualDesktopRuntime:
                rt = VirtualDesktopRuntime()
                bucket.append(rt)
                return rt

            app = create_ui_app(
                base_cfg,
                virtual_runtime=True,
                runtime_factory=_factory,
                state_dir=tmp_path / f"life_{mode}",
            )
            hub = app.state.mysky_ui_hub
            gate = _PauseGate()
            await hub.register(gate)

            start_t = asyncio.create_task(hub.start_goal("first"))
            await asyncio.wait_for(gate.entered.wait(), timeout=4.0)
            if mode == "stop":
                stopped = await hub.stop_goal("user")
                assert stopped is True
                assert hub.status_dict()["state"] == "idle"
                assert created[0].buttons[0].clicked_count == 0
            elif mode == "supersede":
                await hub.start_goal("second")
                if hub._task is not None:
                    await asyncio.wait_for(hub._task, timeout=5.0)
            elif mode == "disconnect":
                hub.unregister(gate)

            gate.release.set()
            await start_t
            if hub._task is not None:
                await asyncio.wait_for(hub._task, timeout=5.0)

            actual = [rt.buttons[0].clicked_count for rt in created]
            assert actual == expected_clicks, f"mode={mode}: {actual} != {expected_clicks}"
            await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_server_e2e_confirm_hit_deny_recording_and_audio_relay(
    tmp_path: pathlib.Path,
) -> None:
    # (500, 500) hits VirtualButton("CONFIRM", 540..740, 310..410) on 1280x720.
    planner = ScriptedPlanner(
        actions=[
            DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q"), reason="Close app"),
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(x=500, y=500),
                label="CONFIRM",
                reason="Click confirm",
            ),
            DesktopAction(kind=ActionKind.DONE, reason="All done"),
        ]
    )
    gw_cfg = replace(AppSettings(), model=replace(AppSettings().model, provider="mock"))
    gw_app = create_gateway_app(gw_cfg, planner=planner, asr=MockASRBackend(["停下"]))
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    runtime = VirtualDesktopRuntime()
    state_dir = tmp_path / "e2e_state"
    ui_cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        safety=replace(AppSettings().safety, mode="supervised"),
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: runtime,
        state_dir=state_dir,
    )
    ui_server = uvicorn.Server(uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error"))
    ui_task = asyncio.create_task(ui_server.serve())
    while not ui_server.started:
        await asyncio.sleep(0.01)
    ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
    token = ui_app.state.mysky_ui_token

    try:
        import websockets

        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as api_client:
            t_hud = (await api_client.post("/api/ws-ticket", json={"scope": "hud"})).json()[
                "ticket"
            ]
            t_aud1 = (await api_client.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                "ticket"
            ]
            t_aud2 = (await api_client.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                "ticket"
            ]

        ws_url = f"ws://127.0.0.1:{ui_port}/ws/hud"
        async with websockets.connect(
            ws_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_hud}"),
            ],
        ) as ws:
            snap = json.loads(await ws.recv())
            assert snap["type"] == "snapshot"

            # Enable real local session trace recording.
            await ws.send(json.dumps({"type": "recording.set", "enabled": True}))
            rec_msg = json.loads(await ws.recv())
            assert rec_msg["type"] == "settings.updated"
            assert rec_msg["settings"]["record_session"] is True

            # Run 1: deny confirmation -> CONFIRM button must remain 0 clicks.
            await ws.send(json.dumps({"type": "task.start", "goal": "Deny risky"}))
            for _ in range(25):
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if ev.get("type") == "confirm.request":
                    assert "hotkey cmd+q" in ev["describe"]
                    await ws.send(
                        json.dumps(
                            {
                                "type": "confirm.reply",
                                "request_id": ev["request_id"],
                                "approved": False,
                            }
                        )
                    )
                elif ev.get("type") == "notice" and ev.get("kind") == "error":
                    break
            assert runtime.buttons[0].clicked_count == 0

            # Run 2: approve confirmation -> CONFIRM button clicked once & JSONL trace written (0o600).
            await ws.send(json.dumps({"type": "task.start", "goal": "Approve target"}))
            seen_done = False
            for _ in range(30):
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if ev.get("type") == "confirm.request":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "confirm.reply",
                                "request_id": ev["request_id"],
                                "approved": True,
                            }
                        )
                    )
                elif ev.get("type") == "notice" and ev.get("kind") == "done":
                    seen_done = True
                    break
            assert seen_done is True
            assert runtime.buttons[0].clicked_count == 1

            trace_files = sorted((state_dir / "sessions").glob("run-*.jsonl"))
            assert len(trace_files) >= 2
            if sys.platform != "win32":
                assert stat.S_IMODE(trace_files[-1].stat().st_mode) == 0o600
            entries = [
                json.loads(line)
                for line in trace_files[-1].read_text(encoding="utf-8").splitlines()
            ]
            assert entries[0]["event"] == "run.start"
            assert "goal" not in entries[0]
            assert any(e["event"] == "step" and e["action_kind"] == "click" for e in entries)
            assert entries[-1]["event"] == "run.end" and entries[-1]["completed"] is True

        # Audio WS proxy streams synthetic speech via gateway channel and returns final stop transcript.
        cur_gw = ui_app.state.mysky_ui_store.get()
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur_gw.revision, voice_channel="gateway")
        )
        audio_url = f"ws://127.0.0.1:{ui_port}/ws/hud-audio"
        async with websockets.connect(
            audio_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_aud1}"),
            ],
        ) as aws:
            ready = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
            assert ready["type"] == "audio.ready"
            pcm = (np.sin(2 * np.pi * 440 * np.arange(5600) / 16000) * 6500).astype("<i2").tobytes()
            await aws.send(pcm)
            await aws.send(json.dumps({"type": "flush"}))
            final_ev: dict[str, Any] = {}
            for _ in range(5):
                ev = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
                if ev.get("type") == "transcript.final":
                    final_ev = ev
                    break
            assert final_ev.get("is_stop") is True
            assert final_ev.get("text") == "停下"

        # Disabling voice_channel rejects /ws/hud-audio with audio.error (never audio.ready).
        cur = ui_app.state.mysky_ui_store.get()
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur.revision, voice_channel="off")
        )
        async with websockets.connect(
            audio_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_aud2}"),
            ],
        ) as aws_off:
            err_ev = json.loads(await asyncio.wait_for(aws_off.recv(), timeout=3.0))
            assert err_ev["type"] == "audio.error"
    finally:
        ui_server.should_exit = True
        gw_server.should_exit = True
        await asyncio.gather(ui_task, gw_task)


@pytest.mark.asyncio
async def test_audio_relay_teardown_leaves_no_pending_tasks_on_cancel(
    tmp_path: pathlib.Path,
) -> None:
    class _FakeWs:
        def __init__(self, token: str) -> None:
            self.headers = {"host": "127.0.0.1:8765", UI_TOKEN_HEADER: token}
            self.query_params: dict[str, str] = {}
            self.client = type("C", (), {"host": "127.0.0.1"})()
            self.waiting = asyncio.Event()
            self.sent: list[str] = []
            self.closed = False

        async def accept(self, subprotocol: str | None = None) -> None:
            return None

        async def send_json(self, msg: dict[str, Any]) -> None:
            self.sent.append(str(msg.get("type")))

        async def close(self, code: int = 1000) -> None:
            self.closed = True

        async def receive(self) -> dict[str, Any]:
            self.waiting.set()
            await asyncio.Event().wait()
            return {"type": "websocket.disconnect"}

    class _FakeUpstream:
        def __init__(self) -> None:
            self.waiting = asyncio.Event()
            self.end = asyncio.Event()
            self.closed = False

        async def __aenter__(self) -> _FakeUpstream:
            return self

        async def __aexit__(self, *args: Any) -> None:
            self.closed = True
            self.end.set()

        def __aiter__(self) -> _FakeUpstream:
            return self

        async def __anext__(self) -> str:
            self.waiting.set()
            await self.end.wait()
            raise StopAsyncIteration

    for mode in ("normal", "cancel"):
        app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / mode)
        cur_rev = app.state.mysky_ui_store.get().revision
        app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur_rev, voice_channel="gateway")
        )
        endpoint = next(r.endpoint for r in app.routes if getattr(r, "name", "") == "ws_hud_audio")
        fake_client = _FakeWs(app.state.mysky_ui_token)
        fake_upstream = _FakeUpstream()
        before_tasks = asyncio.all_tasks()
        with patch("mysky.ui_server.websockets.connect", return_value=fake_upstream):
            parent = asyncio.create_task(endpoint(fake_client))
            await asyncio.wait_for(
                asyncio.gather(fake_client.waiting.wait(), fake_upstream.waiting.wait()),
                timeout=2.0,
            )
            if mode == "cancel":
                parent.cancel()
            else:
                fake_upstream.end.set()
            await asyncio.gather(parent, return_exceptions=True)
            for _ in range(5):
                await asyncio.sleep(0)
        leaked = asyncio.all_tasks() - before_tasks
        assert leaked == set(), f"mode={mode} leaked tasks: {leaked}"
        assert fake_client.closed is True
        assert fake_upstream.closed is True


@pytest.mark.asyncio
async def test_confirm_cancel_race_never_leaves_hub_stuck_in_waiting_user(
    tmp_path: pathlib.Path,
) -> None:
    import threading

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "race")
    hub = app.state.mysky_ui_hub
    loop = asyncio.get_running_loop()
    hub._run_id = 1
    hub._state = "running"
    confirm_cb = hub._make_confirm_callback(loop, run_id=1)

    entered = threading.Event()
    release = threading.Event()

    class _SlowLock:
        def __init__(self) -> None:
            self._inner = threading.Lock()
            self._exits = 0

        def __enter__(self) -> None:
            self._inner.acquire()

        def __exit__(self, *args: Any) -> None:
            self._exits += 1
            self._inner.release()
            if self._exits == 1:
                entered.set()
                release.wait(2.0)

    hub._confirm_lock = _SlowLock()  # type: ignore[assignment]
    result_box: list[bool] = []

    def _run_cb() -> None:
        result_box.append(
            confirm_cb(DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")), "risky")
        )

    worker = threading.Thread(target=_run_cb)
    worker.start()
    assert await asyncio.to_thread(entered.wait, 2.0) is True
    hub._invalidate_active_sync()
    assert hub._state == "idle"
    release.set()
    await asyncio.to_thread(worker.join, 2.0)
    await asyncio.sleep(0.05)

    assert result_box == [False]
    assert hub._state == "idle"
    assert hub.status_dict()["active"] is False


@pytest.mark.asyncio
async def test_ui_cli_subprocess_logs_never_leak_token_on_accept_or_reject(
    tmp_path: pathlib.Path,
) -> None:
    import re
    import secrets
    import sys

    import websockets

    marker = secrets.token_urlsafe(24)
    env = dict(os.environ)
    env["MYSKY_UI_TOKEN"] = marker
    env["MYSKY_HOME"] = str(tmp_path / "cli_home")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mysky.cli",
        "ui",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--virtual",
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        port = 0
        assert proc.stderr is not None
        collected_startup = bytearray()
        for _ in range(40):
            line = await asyncio.wait_for(proc.stderr.readline(), timeout=5.0)
            if not line:
                break
            collected_startup.extend(line)
            m = re.search(rb"http://127\.0\.0\.1:(\d+)", line)
            if m:
                port = int(m.group(1))
                break
        assert port > 0

        # 1) Rejected legacy query-token WS attempt must fail AND not leak marker into server logs.
        with pytest.raises(websockets.exceptions.WebSocketException):
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/hud?token={marker}"):
                pass

        # 2) Valid ticket-authenticated HUD WS attempt must succeed AND not leak marker into logs.
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            headers={UI_TOKEN_HEADER: marker},
            trust_env=False,
        ) as client:
            ticket = (await client.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/ws/hud",
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{ticket}"),
            ],
        ) as ws:
            snap = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            assert snap["type"] == "snapshot"
    finally:
        proc.terminate()
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()

    combined = bytes(collected_startup) + out + err
    assert marker.encode("utf-8") not in combined
    assert b"?token=" not in combined


@pytest.mark.asyncio
async def test_cli_override_disk_missing_url_delete_and_supersede_confirm_and_trace_safety(
    tmp_path: pathlib.Path,
) -> None:
    import secrets

    from mysky import cli

    marker = secrets.token_hex(10)
    a = "wss://first.invalid/ws/session"
    b = "wss://second.invalid/ws/session"
    down = "ws://first.invalid/ws/session"

    # 1. Disk missing gateway_url drops orphaned disk token; deleting file drops cached token.
    d_state = tmp_path / "disk_edges"
    d_state.mkdir()
    (d_state / "ui_settings.json").write_text(
        json.dumps({"gateway_auth_token": marker}), encoding="utf-8"
    )
    assert UiSettingsStore(d_state, UiSettings()).get().gateway_auth_token == ""
    (d_state / "ui_settings.json").write_text(
        json.dumps({"gateway_url": a, "gateway_auth_token": marker}), encoding="utf-8"
    )
    st = UiSettingsStore(d_state, UiSettings())
    assert st.get().gateway_auth_token == marker
    # Deleting ui_settings.json then immediately calling update() without prior get() must
    # enforce stale_revision and never resurrect the deleted gateway_auth_token.
    st_direct = UiSettingsStore(d_state, UiSettings())
    saved = st_direct.update(UiSettingsPatch(work_mode="step", expected_revision=1))
    assert saved.revision == 2
    assert saved.gateway_auth_token == marker
    st_direct.file_path.unlink()
    with pytest.raises(ValueError, match="stale_revision"):
        st_direct.update(UiSettingsPatch(work_mode="continuous", expected_revision=2))
    assert not st_direct.file_path.exists()
    assert st_direct.get().gateway_auth_token == ""
    assert st.get().gateway_auth_token == ""

    # 2. CLI `--gateway-url` cross-origin / TLS downgrade drops inherited env token.
    seen_token: list[str] = []
    for url, expect_retained in ((a, True), (b, False), (down, False)):

        class _CaptureServer:
            def __init__(self, config: Any) -> None:
                self._app = config.app

            def run(self) -> None:
                seen_token.append(self._app.state.mysky_ui_store.get().gateway_auth_token)

        home = tmp_path / f"cli_{expect_retained}_{url.split(':')[0]}"
        with (
            patch.dict(
                os.environ,
                {
                    "MYSKY_HOME": str(home),
                    "MYSKY_GATEWAY_URL": a,
                    "MYSKY_GATEWAY_AUTH_TOKEN": marker,
                },
            ),
            patch.object(cli.uvicorn, "Server", _CaptureServer),
        ):
            assert cli.main(["ui", "--virtual", "--gateway-url", url]) == 0
        assert (seen_token[-1] == marker) is expect_retained

    # 3. Immediate cancel writes run.end AND ASK trace records closed enum reason_code (no free text).
    gw_app = create_gateway_app(
        AppSettings(),
        planner=ScriptedPlanner([DesktopAction(kind=ActionKind.ASK, reason=marker)]),
    )
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
    base_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
    try:
        for mode in ("immediate_cancel", "ask"):
            rec_dir = tmp_path / f"rec_{mode}"
            ui_app = create_ui_app(base_cfg, virtual_runtime=True, state_dir=rec_dir)
            ui_app.state.mysky_ui_store.update(UiSettingsPatch(record_session=True))
            hub = ui_app.state.mysky_ui_hub
            await hub.start_goal(marker)
            if mode == "immediate_cancel":
                await hub.stop_goal("instant")
            else:
                assert hub._task is not None
                await asyncio.wait_for(hub._task, timeout=5.0)
            await hub.close()
            trace_file = next((rec_dir / "sessions").glob("*.jsonl"))
            rows = [
                json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
            ]
            assert rows[0]["event"] == "run.start"
            assert rows[-1]["event"] == "run.end"
            assert marker not in trace_file.read_text(encoding="utf-8")

        # 4. Superseding a task waiting for confirmation broadcasts `confirm.resolved`.
        sup_app = create_ui_app(base_cfg, virtual_runtime=True, state_dir=tmp_path / "sup_cfm")
        sup_hub = sup_app.state.mysky_ui_hub
        captured: list[dict[str, Any]] = []

        class _Sink:
            async def send_json(self, payload: dict[str, Any]) -> None:
                captured.append(payload)

        await sup_hub.register(_Sink())
        p = _PendingConfirm(
            request_id="cfm-sup-1", run_id=1, describe="hotkey cmd+q", reason="risky"
        )
        sup_hub._run_id = 1
        sup_hub._state = "waiting_user"
        sup_hub._pending_confirm = p
        await sup_hub.start_goal("new goal")
        assert any(
            m.get("type") == "confirm.resolved"
            and m.get("request_id") == "cfm-sup-1"
            and m.get("approved") is False
            for m in captured
        )
        await sup_hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_hub_monotonic_status_seq_and_scoped_cancel_req_id(
    tmp_path: pathlib.Path,
) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "seq_scope")
    hub = app.state.mysky_ui_hub
    s0 = hub.status_dict()
    assert s0["run_id"] == 0 and s0["status_seq"] == 0

    started = await hub.start_goal("task A", client_req_id="hud-a-1")
    assert started is True
    s1 = hub.status_dict()
    assert s1["active"] is True
    assert s1["run_id"] > s0["run_id"]
    assert s1["status_seq"] > s0["status_seq"]
    assert s1["client_req_id"] == "hud-a-1"

    # Scoped cancel for a different client_req_id must NOT stop task A.
    stopped_other = await hub.stop_goal("esc_key", cancel_req_id="hud-b-1")
    assert stopped_other is False
    assert hub.status_dict()["active"] is True
    assert hub.status_dict()["client_req_id"] == "hud-a-1"

    # Pre-cancelled client_req_id is ignored if it later arrives.
    assert await hub.start_goal("stale task B", client_req_id="hud-b-1") is False
    assert hub.status_dict()["client_req_id"] == "hud-a-1"

    # Scoped cancel for the matching client_req_id stops task A and bumps status_seq.
    stopped_own = await hub.stop_goal("esc_key", cancel_req_id="hud-a-1")
    assert stopped_own is True
    s2 = hub.status_dict()
    assert s2["active"] is False
    assert s2["run_id"] > s1["run_id"]
    assert s2["status_seq"] > s1["status_seq"]
    assert s2["client_req_id"] is None
    await hub.close()


def test_legacy_confirm_destructive_ignored_and_supervised_confirm_enforced(
    tmp_path: pathlib.Path,
) -> None:
    state_dir = tmp_path / "legacy_cfg"
    state_dir.mkdir()
    (state_dir / "ui_settings.json").write_text(
        json.dumps(
            {
                "work_mode": "step",
                "safety_mode": "supervised",
                "confirm_destructive": False,
                "revision": 3,
            }
        ),
        encoding="utf-8",
    )

    store = UiSettingsStore(state_dir, UiSettings())
    loaded = store.get()
    assert loaded.work_mode == "step"
    assert loaded.safety_mode == "supervised"
    assert loaded.revision == 3
    assert "confirm_destructive" not in loaded.public_dict()
    assert "confirm_destructive" not in loaded.disk_dict()

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    with TestClient(app) as client:
        resp = client.get("/api/settings", headers=_auth_headers(app))
        assert resp.status_code == 200
        body = resp.json()
        assert body["work_mode"] == "step"
        assert "confirm_destructive" not in body

        # Legacy clients sending `confirm_destructive` in PUT payload are accepted via extra="ignore".
        upd = client.put(
            "/api/settings",
            headers=_auth_headers(app),
            json={"expected_revision": 3, "confirm_destructive": False, "max_steps": 15},
        )
        assert upd.status_code == 200
        assert upd.json()["max_steps"] == 15
        assert "confirm_destructive" not in upd.json()

    # Persisted disk file no longer writes the deprecated field.
    persisted = json.loads((state_dir / "ui_settings.json").read_text(encoding="utf-8"))
    assert "confirm_destructive" not in persisted

    # Supervised mode continues to enforce destructive confirmation without passing removed field.
    merged_app_cfg = store.get().to_app_settings(AppSettings())
    assert merged_app_cfg.safety.mode == "supervised"
    guard = SafetyGuard(merged_app_cfg.safety)
    verdict_hotkey = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")),
        window_title="Editor",
        frame_digest="f1",
    )
    assert verdict_hotkey.allowed is False
    assert verdict_hotkey.requires_confirmation is True
    verdict_model = guard.check_action(
        DesktopAction(
            kind=ActionKind.CLICK,
            target=NormCoord(x=500, y=500),
            risk="destructive",
        ),
        window_title="Editor",
        frame_digest="f2",
    )
    assert verdict_model.allowed is False
    assert verdict_model.requires_confirmation is True


@pytest.mark.asyncio
async def test_ui_direct_duplex_probe_no_mode_exposure_and_e2e_run(
    tmp_path: pathlib.Path,
) -> None:
    import websockets as ws_lib

    from mysky.config import DuplexSettings, ModelSettings, SafetySettings
    from mysky.duplex import RealtimeDuplexPlanner

    # 1. Local UI settings/status/WS snapshot never expose duplex_mode or grounding_model,
    #    and legacy disk files containing stale duplex_mode keys load cleanly.
    state_dir = tmp_path / "duplex_ui_state"
    ui_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    with TestClient(ui_app) as client:
        s0 = client.get("/api/settings", headers=_auth_headers(ui_app)).json()
        assert "duplex_mode" not in s0
        st0 = client.get("/api/status", headers=_auth_headers(ui_app)).json()
        assert "duplex_mode" not in st0

        with client.websocket_connect("/ws/hud", headers=_auth_headers(ui_app)) as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert "duplex_mode" not in snap["settings"]
            assert "duplex_mode" not in snap["status"]

    legacy_dir = tmp_path / "duplex_legacy"
    legacy_dir.mkdir()
    (legacy_dir / "ui_settings.json").write_text(
        json.dumps({"duplex_mode": "invalid_mode", "work_mode": "step"}),
        encoding="utf-8",
    )
    rec = UiSettingsStore(legacy_dir, UiSettings()).get()
    assert rec.work_mode == "step"
    assert not hasattr(rec, "duplex_mode")

    # 2. Live gateway probe + E2E full-duplex AURA Skydive-17 run via UiControlHub.
    async def _aura_handler(ws: Any) -> None:
        user_text = ""
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                eb = msg["session"]["extra_body"]
                user_text = str(eb.get("aura_user_text") or "")
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                delta = (
                    "<|respond|>move 500,500\nclick"
                    if "Step: 1" in user_text
                    else "<|respond|>stop"
                )
                await ws.send(
                    json.dumps({"type": "response.output_audio_transcript.delta", "delta": delta})
                )
                await ws.send(
                    json.dumps({"type": "response.done", "response": {"status": "completed"}})
                )

    async with ws_lib.serve(_aura_handler, "127.0.0.1", 0) as aura_srv:
        aura_port = aura_srv.sockets[0].getsockname()[1]
        duplex_cfg = DuplexSettings(
            ws_url=f"ws://127.0.0.1:{aura_port}/v1/realtime?duplex=1",
            model="AURA_2",
            profile="aura_silent",
        )
        gw_cfg = AppSettings(
            model=ModelSettings(provider="duplex"),
            duplex=duplex_cfg,
            safety=SafetySettings(mode="autonomous"),
        )
        gw_app = create_gateway_app(gw_cfg, planner=RealtimeDuplexPlanner(duplex_cfg))
        gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
        gw_task = asyncio.create_task(gw_srv.serve())
        while not gw_srv.started:
            await asyncio.sleep(0.01)
        try:
            gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
            gw_url = f"ws://127.0.0.1:{gw_port}/ws/session"
            e2e_cfg = replace(
                AppSettings(),
                gateway_url=gw_url,
                safety=SafetySettings(mode="autonomous"),
            )
            rt = VirtualDesktopRuntime()
            e2e_ui = create_ui_app(
                e2e_cfg,
                virtual_runtime=True,
                runtime_factory=lambda: rt,
                state_dir=tmp_path / "e2e_ui",
            )

            # Verify /api/gateway/probe returns clean duplex metadata without mode fields.
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=e2e_ui), base_url="http://127.0.0.1"
            ) as probe_client:
                probe = await probe_client.post(
                    "/api/gateway/probe",
                    headers=_auth_headers(e2e_ui),
                    json={"gateway_url": gw_url},
                )
                assert probe.status_code == 200
                pdata = probe.json()
                assert pdata["ok"] is True
                assert pdata["provider"] == "duplex"
                assert pdata["model"] == "AURA_2"
                assert pdata["duplex_profile"] == "aura_silent"
                assert pdata["action_format"] == "skydive_17"
                assert "duplex_mode" not in pdata
                assert "duplex_modes" not in pdata
                assert "grounding_model" not in pdata

            hub = e2e_ui.state.mysky_ui_hub
            await hub.start_goal("Click CONFIRM")
            assert hub._task is not None
            await asyncio.wait_for(hub._task, timeout=5.0)
            assert rt.buttons[0].clicked_count == 1
            await hub.close()
        finally:
            gw_srv.should_exit = True
            await gw_task


@pytest.mark.asyncio
async def test_ui_hub_barge_in_resume_steer_confirm_yield_idle_fallback_and_probe_passthrough(
    tmp_path: pathlib.Path,
) -> None:
    import websockets as ws_lib

    from mysky.config import GatewaySettings, SafetySettings

    # 1. /api/gateway/probe passes through boolean duplex_streaming & live_steering when present.
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "probe_cap")
    responses = [
        {"ok": True, "protocol": "mysky.v1", "duplex_streaming": True, "live_steering": True},
        {"ok": True, "protocol": "mysky.v1"},
    ]
    idx = [0]

    def _probe_handler(_req: httpx.Request) -> httpx.Response:
        body = responses[idx[0]]
        idx[0] += 1
        return httpx.Response(200, json=body)

    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs, transport=httpx.MockTransport(_probe_handler), trust_env=False
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        r_cap = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_cap.status_code == 200
        cap_json = r_cap.json()
        assert cap_json["duplex_streaming"] is True
        assert cap_json["live_steering"] is True

        r_leg = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_leg.status_code == 200
        leg_json = r_leg.json()
        assert "duplex_streaming" not in leg_json
        assert "live_steering" not in leg_json

    # 2. Live HUD WS: task.barge_in / task.resume / task.steer (active + confirm yield + idle fallback).
    wait_started = asyncio.Event()
    barge_seen = asyncio.Event()
    resume_seen = asyncio.Event()
    steer_events: list[dict[str, Any]] = []
    goal_starts: list[str] = []

    async def _duplex_ws_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "hud-duplex",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        goal_text = ""
        turn_n = 0
        steered_once = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                goal_text = str(msg.get("goal") or "")
                goal_starts.append(goal_text)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "turn.silent",
                                "session_id": "hud-duplex",
                                "revision": 1,
                                "frame_seq": seq,
                            }
                        )
                    )
            elif mtype == "goal.barge_in":
                barge_seen.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resume_seen.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                steered_once = True
                steer_events.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "turn.request":
                turn_n += 1
                if goal_text == "空闲补发任务":
                    act: dict[str, Any] = (
                        {"action": "click", "x": 500, "y": 500}
                        if turn_n == 1
                        else {"action": "done", "reason": "fallback_started_ok"}
                    )
                elif not steered_once:
                    if turn_n == 1:
                        wait_started.set()
                        act = {"action": "wait", "duration_ms": 5000}
                    elif turn_n == 2:
                        # Trigger confirmation modal -> barge_in yields safely without killing run.
                        act = {"action": "hotkey", "keys": ["cmd", "q"]}
                    else:
                        # Second confirmation modal -> task.steer yields safely and redirects.
                        act = {"action": "hotkey", "keys": ["cmd", "w"]}
                elif turn_n <= 4:
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "steered_done"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"hud-{turn_n}",
                            "action": act,
                        }
                    )
                )

    runtime = VirtualDesktopRuntime()
    state_dir = tmp_path / "hud_steer_state"
    async with ws_lib.serve(_duplex_ws_gw, "127.0.0.1", 0) as gw_srv:
        gw_port = gw_srv.sockets[0].getsockname()[1]
        ui_cfg = replace(
            AppSettings(),
            gateway=GatewaySettings(max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=SafetySettings(mode="supervised", max_steps=10),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: runtime,
            state_dir=state_dir,
        )
        cur_rev = ui_app.state.mysky_ui_store.get().revision
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur_rev, record_session=True)
        )
        ui_server = uvicorn.Server(
            uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error")
        )
        ui_task = asyncio.create_task(ui_server.serve())
        while not ui_server.started:
            await asyncio.sleep(0.01)
        ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
        token = ui_app.state.mysky_ui_token

        try:
            async with ws_lib.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                additional_headers={UI_TOKEN_HEADER: token},
            ) as ws:
                snap = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                assert snap["type"] == "snapshot"
                assert snap["status"]["state"] == "idle"
                assert snap["status"]["barge_in"] is False

                async def _recv_until(pred: Any) -> list[dict[str, Any]]:
                    bag: list[dict[str, Any]] = []
                    for _ in range(40):
                        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=4.0))
                        bag.append(ev)
                        if pred(ev):
                            return bag
                    raise AssertionError(f"Expected event not received; saw: {bag}")

                await ws.send(json.dumps({"type": "task.start", "goal": "初始任务"}))
                await asyncio.wait_for(wait_started.wait(), timeout=3.0)
                await asyncio.sleep(0.05)

                # A) Barge-in & resume during WAIT keeps task alive and toggles status.barge_in.
                await ws.send(json.dumps({"type": "task.barge_in"}))
                await asyncio.wait_for(barge_seen.wait(), timeout=2.0)
                ev_barge = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is True
                )
                assert ev_barge[-1]["status"]["state"] == "running"

                await ws.send(json.dumps({"type": "task.resume"}))
                await asyncio.wait_for(resume_seen.wait(), timeout=2.0)
                await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is False
                )

                # B) First confirm.request -> task.barge_in safely denies confirm without killing run.
                await _recv_until(lambda e: e.get("type") == "confirm.request")
                await ws.send(json.dumps({"type": "task.barge_in"}))
                ev_cfm_barge = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is True
                )
                assert any(
                    e.get("type") == "confirm.resolved" and e.get("approved") is False
                    for e in ev_cfm_barge
                )
                assert ev_cfm_barge[-1]["status"]["state"] == "running"
                await ws.send(json.dumps({"type": "task.resume"}))

                # C) Second confirm.request -> task.steer safely yields confirm & steers in-place.
                await _recv_until(lambda e: e.get("type") == "confirm.request")
                steer_text = "别关窗口，直接点确认"
                await ws.send(json.dumps({"type": "task.steer", "text": steer_text}))
                ev_done = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("state") == "idle"
                )
                assert any(
                    e.get("type") == "confirm.resolved" and e.get("approved") is False
                    for e in ev_done
                )
                assert any(
                    e.get("type") == "notice"
                    and e.get("kind") == "action"
                    and e.get("text") == f"已按新指令调整：{steer_text}"
                    for e in ev_done
                )
                assert any(e.get("type") == "notice" and e.get("kind") == "done" for e in ev_done)
                assert ev_done[-1]["status"]["barge_in"] is False
                assert runtime.hotkeys == []
                assert runtime.buttons[0].clicked_count == 1
                assert len(steer_events) == 1
                assert steer_events[0]["revision"] == 1
                assert steer_events[0]["text"] == steer_text

                # Verify trace recorded goal.steer without leaking raw steering text.
                trace_files = sorted((state_dir / "sessions").glob("run-*.jsonl"))
                assert trace_files
                raw_trace = trace_files[-1].read_text(encoding="utf-8")
                assert steer_text not in raw_trace
                trace_rows = [json.loads(line) for line in raw_trace.splitlines()]
                assert any(
                    r.get("event") == "goal.steer" and r.get("steer_len") == len(steer_text)
                    for r in trace_rows
                )

                # D) Idle race: task.steer when no task is active seamlessly falls back to start_goal.
                await ws.send(json.dumps({"type": "task.steer", "text": "空闲补发任务"}))
                ev_fb = await _recv_until(
                    lambda e: e.get("type") == "notice" and e.get("kind") == "done"
                )
                assert ev_fb[-1]["text"] == "fallback_started_ok"
                assert runtime.buttons[0].clicked_count == 2
                assert goal_starts == ["初始任务", "空闲补发任务"]
        finally:
            ui_server.should_exit = True
            await ui_task


@pytest.mark.asyncio
async def test_ui_native_audio_passthrough_status_capabilities_and_legacy_fallback(
    tmp_path: pathlib.Path,
) -> None:
    """UI server exposes AV capabilities on /api/status & /ws/hud and routes active mic PCM natively."""
    import websockets as ws_lib

    from mysky.config import GatewaySettings, SafetySettings

    # 1. /api/gateway/probe caches action_format, native_audio_stream, video_stream_fps onto /api/status.
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "av_probe")

    def _av_probe_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ok": True,
                "protocol": "mysky.v1",
                "duplex_streaming": True,
                "live_steering": True,
                "action_format": "compact",
                "native_audio_stream": True,
                "external_asr_configured": True,
                "video_stream_fps": 6.0,  # clamped to 4.0
            },
        )

    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs, transport=httpx.MockTransport(_av_probe_handler), trust_env=False
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        st_before = client.get("/api/status", headers=_auth_headers(probe_app)).json()
        assert st_before["action_format"] == "json"
        assert st_before["native_audio_stream"] is False
        assert st_before["video_stream_fps"] == 0.0

        r_probe = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_probe.status_code == 200
        pj = r_probe.json()
        assert pj["action_format"] == "compact"
        assert pj["native_audio_stream"] is True
        assert pj["external_asr_configured"] is True
        assert pj["video_stream_fps"] == 4.0

        st_after = client.get("/api/status", headers=_auth_headers(probe_app)).json()
        assert st_after["action_format"] == "compact"
        assert st_after["native_audio_stream"] is True
        assert st_after["external_asr_configured"] is True
        assert st_after["video_stream_fps"] == 4.0

    # 2. Live /ws/hud-audio routes active tasks natively and seamlessly falls back to upstream
    #    /ws/audio on the SAME socket once the task ends.
    wait_started = asyncio.Event()
    audio_chunks_seen: list[dict[str, Any]] = []
    audio_commits_seen: list[dict[str, Any]] = []
    upstream_idle_bytes: list[int] = []

    async def _native_gw(ws: Any) -> None:
        req = getattr(ws, "request", None)
        path = str(getattr(req, "path", "/ws/session") or "/ws/session")
        if path.endswith("/ws/audio"):
            buf_len = 0
            async for raw in ws:
                if isinstance(raw, bytes):
                    buf_len += len(raw)
                else:
                    ctrl = json.loads(raw)
                    if ctrl.get("type") == "reset":
                        buf_len = 0
                    elif ctrl.get("type") == "flush":
                        upstream_idle_bytes.append(buf_len)
                        buf_len = 0
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "transcript.final",
                                    "text": "空闲语音指令",
                                    "is_stop": False,
                                    "suppressed": False,
                                    "utterance_id": 1,
                                }
                            )
                        )
            return

        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "ui-native-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "action_format": "compact",
                    "native_audio_stream": True,
                    "video_stream_fps": 2.0,
                }
            )
        )
        seq = 0
        turn_n = 0
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "ui-native-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "ui-native-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.chunk":
                assert "pcm16_b64" in msg and "audio_b64" not in msg
                audio_chunks_seen.append(msg)
            elif mtype == "audio.commit":
                assert msg.get("auto_steer") is True
                assert msg.get("auto_plan") is False
                audio_commits_seen.append(msg)
                steered = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "请点击确认",
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": True,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    )
                )
            elif mtype == "frame.push":
                trig = msg.get("trigger")
                if trig == "stream":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "frame.ack",
                                "frame_seq": msg["frame_seq"],
                                "trigger": "stream",
                            }
                        )
                    )
                else:
                    seq = msg["frame_seq"]
                    await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                assert msg.get("frame_seq") == seq
                turn_n += 1
                if not steered:
                    wait_started.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 5000}
                elif turn_n == 2:
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "ui_native_done"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "ui-native-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"ui-na-{turn_n}",
                            "action": act,
                        }
                    )
                )

    runtime = VirtualDesktopRuntime()
    async with ws_lib.serve(_native_gw, "127.0.0.1", 0) as gw_srv:
        gw_port = gw_srv.sockets[0].getsockname()[1]
        ui_cfg = replace(
            AppSettings(),
            gateway=GatewaySettings(max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: runtime,
            state_dir=tmp_path / "ui_native_state",
        )
        cur_native_rev = ui_app.state.mysky_ui_store.get().revision
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur_native_rev, voice_channel="gateway")
        )
        ui_server = uvicorn.Server(
            uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error")
        )
        ui_task = asyncio.create_task(ui_server.serve())
        while not ui_server.started:
            await asyncio.sleep(0.01)
        ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
        token = ui_app.state.mysky_ui_token

        try:
            async with ws_lib.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                additional_headers={UI_TOKEN_HEADER: token},
            ) as hud_ws:
                snap = json.loads(await asyncio.wait_for(hud_ws.recv(), timeout=3.0))
                assert snap["type"] == "snapshot"
                assert snap["status"]["native_audio_stream"] is False

                await hud_ws.send(json.dumps({"type": "task.start", "goal": "等待语音纠偏"}))
                await asyncio.wait_for(wait_started.wait(), timeout=3.0)

                # Wait for HUD status to advertise welcome capabilities.
                cap_status: dict[str, Any] = {}
                for _ in range(15):
                    ev = json.loads(await asyncio.wait_for(hud_ws.recv(), timeout=3.0))
                    if ev.get("type") == "status" and ev["status"].get("native_audio_stream"):
                        cap_status = ev["status"]
                        break
                assert cap_status.get("action_format") == "compact"
                assert cap_status.get("native_audio_stream") is True
                assert cap_status.get("video_stream_fps") == 2.0

                # Open /ws/hud-audio while active and keep it open across task completion -> idle!
                async with ws_lib.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                    additional_headers={UI_TOKEN_HEADER: token},
                ) as audio_ws:
                    ready = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert ready["type"] == "audio.ready"
                    assert ready.get("native_audio") is True

                    pcm = (
                        (np.sin(2 * np.pi * 440 * np.arange(5600) / 16000) * 6500)
                        .astype("<i2")
                        .tobytes()
                    )
                    await audio_ws.send(pcm)
                    first_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert first_ev["type"] in {"speech_start", "barge_in"}
                    native_utt_id = str(first_ev.get("utterance_id") or "")
                    assert native_utt_id.startswith("native-")
                    assert native_utt_id.endswith("-1")

                    await audio_ws.send(json.dumps({"type": "flush"}))
                    final_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert final_ev["type"] == "transcript.final"
                    assert final_ev["native_audio"] is True
                    assert final_ev["applied_steer"] is True
                    assert final_ev["text"] == "请点击确认"
                    assert final_ev["utterance_id"] == native_utt_id

                    # Wait for task completion and return to idle on HUD.
                    done_notice: dict[str, Any] = {}
                    for _ in range(25):
                        ev = json.loads(await asyncio.wait_for(hud_ws.recv(), timeout=3.0))
                        if ev.get("type") == "notice" and ev.get("kind") == "done":
                            done_notice = ev
                        if ev.get("type") == "status" and ev["status"].get("state") == "idle":
                            break
                    assert done_notice.get("text") == "ui_native_done"

                    # Now idle on the EXACT SAME /ws/hud-audio socket -> routes to upstream /ws/audio
                    # with numeric utterance_id=1 which never collides with native-<hex>-1!
                    await audio_ws.send(pcm)
                    await audio_ws.send(json.dumps({"type": "flush"}))
                    idle_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert idle_ev["type"] == "transcript.final"
                    assert idle_ev["text"] == "空闲语音指令"
                    assert idle_ev.get("suppressed") is False
                    assert str(idle_ev.get("utterance_id")) == "1"
                    assert str(idle_ev.get("utterance_id")) != native_utt_id

                assert runtime.buttons[0].clicked_count == 1
                assert len(audio_chunks_seen) >= 1
                assert len(audio_commits_seen) == 1
                assert upstream_idle_bytes and upstream_idle_bytes[0] > 0
        finally:
            ui_server.should_exit = True
            await ui_task


@pytest.mark.asyncio
async def test_ui_stop_goal_broadcasts_info_notice_not_done(tmp_path: pathlib.Path) -> None:
    """P2-1: manual stop_goal broadcasts kind='info', ok=False so HUD never flashes green done."""
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "stop_notice")
    hub = app.state.mysky_ui_hub
    received: list[dict[str, Any]] = []

    class _Sink:
        async def send_json(self, payload: dict[str, Any]) -> None:
            received.append(payload)

    await hub.register(_Sink())
    assert await hub.start_goal("Long running task") is True
    assert await hub.stop_goal("emergency_stop") is True
    await hub.close()

    stop_notices = [
        m
        for m in received
        if m.get("type") == "notice" and "已停止当前操作（emergency_stop）" in str(m.get("text"))
    ]
    assert len(stop_notices) == 1
    assert stop_notices[0]["kind"] == "info"
    assert stop_notices[0]["ok"] is False


@pytest.mark.asyncio
async def test_ui_native_audio_draft_mode_and_idle_asr_unavailable_error(
    tmp_path: pathlib.Path,
) -> None:
    """voice_auto_send=False sends auto_steer=False; missing upstream /ws/audio reports explicit error."""
    import websockets as ws_lib

    from mysky.config import GatewaySettings, SafetySettings

    wait_started = asyncio.Event()
    commits_seen: list[dict[str, Any]] = []

    async def _session_only_gw(ws: Any) -> None:
        req = getattr(ws, "request", None)
        path = str(getattr(req, "path", "/ws/session") or "/ws/session")
        if not path.endswith("/ws/session"):
            await ws.close(code=1008)
            return
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "draft-only-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": True,
                }
            )
        )
        seq = 0
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "draft-only-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "draft-only-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "audio.commit":
                commits_seen.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "transcript.final",
                            "text": "草稿测试",
                            "is_stop": False,
                            "native_audio": True,
                            "applied_steer": False,
                            "utterance_id": msg.get("utterance_id", ""),
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                wait_started.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "draft-only-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": "d-1",
                            "action": {"action": "wait", "duration_ms": 5000},
                        }
                    )
                )

    def _reject_audio_http(_conn: Any, req: Any) -> Any:
        if getattr(req, "path", "").endswith("/ws/audio"):
            from websockets.http11 import Response as WsResponse

            return WsResponse(404, "Not Found", ws_lib.Headers())
        return None

    runtime = VirtualDesktopRuntime()
    async with ws_lib.serve(
        _session_only_gw, "127.0.0.1", 0, process_request=_reject_audio_http
    ) as gw_srv:
        gw_port = gw_srv.sockets[0].getsockname()[1]
        ui_cfg = replace(
            AppSettings(),
            gateway=GatewaySettings(max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=SafetySettings(mode="autonomous", max_steps=6),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: runtime,
            state_dir=tmp_path / "draft_unavail_state",
        )
        cur_rev = ui_app.state.mysky_ui_store.get().revision
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(
                expected_revision=cur_rev, voice_channel="gateway", voice_auto_send=False
            )
        )
        ui_server = uvicorn.Server(
            uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error")
        )
        ui_task = asyncio.create_task(ui_server.serve())
        while not ui_server.started:
            await asyncio.sleep(0.01)
        ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
        token = ui_app.state.mysky_ui_token

        try:
            async with ws_lib.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                additional_headers={UI_TOKEN_HEADER: token},
            ) as hud_ws:
                await asyncio.wait_for(hud_ws.recv(), timeout=3.0)
                await hud_ws.send(json.dumps({"type": "task.start", "goal": "草稿模式测试"}))
                await asyncio.wait_for(wait_started.wait(), timeout=3.0)

                # Wait for capabilities broadcast.
                for _ in range(15):
                    ev = json.loads(await asyncio.wait_for(hud_ws.recv(), timeout=3.0))
                    if ev.get("type") == "status" and ev["status"].get("native_audio_stream"):
                        break

                # Upstream /ws/audio returns 404 -> falls into resilient native loop.
                async with ws_lib.connect(
                    f"ws://127.0.0.1:{ui_port}/ws/hud-audio",
                    additional_headers={UI_TOKEN_HEADER: token},
                ) as audio_ws:
                    ready = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert ready["type"] == "audio.ready"
                    assert ready["native_audio"] is True

                    pcm = (
                        (np.sin(2 * np.pi * 440 * np.arange(5600) / 16000) * 6500)
                        .astype("<i2")
                        .tobytes()
                    )
                    await audio_ws.send(pcm)
                    first_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert first_ev["type"] in {"speech_start", "barge_in"}
                    await audio_ws.send(json.dumps({"type": "flush"}))
                    draft_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert draft_ev["type"] == "transcript.final"
                    assert draft_ev["text"] == "草稿测试"
                    assert draft_ev["applied_steer"] is False

                    # Verify draft mode sent auto_steer=False and controller stayed paused (0 clicks).
                    assert len(commits_seen) == 1
                    assert commits_seen[0]["auto_steer"] is False
                    assert commits_seen[0]["auto_plan"] is False
                    assert runtime.buttons[0].clicked_count == 0

                    # Stop the task -> speak again while idle -> reconnect fails -> explicit error!
                    await hud_ws.send(json.dumps({"type": "task.stop", "reason": "done_draft"}))
                    for _ in range(15):
                        ev = json.loads(await asyncio.wait_for(hud_ws.recv(), timeout=3.0))
                        if ev.get("type") == "status" and ev["status"].get("state") == "idle":
                            break

                    await audio_ws.send(pcm)
                    ev2 = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert ev2["type"] in {"speech_start", "barge_in"}
                    await audio_ws.send(json.dumps({"type": "flush"}))
                    err_ev = json.loads(await asyncio.wait_for(audio_ws.recv(), timeout=3.0))
                    assert err_ev["type"] == "transcript.final"
                    assert err_ev["suppressed"] is False
                    assert err_ev["error"] == "idle_asr_unavailable"
                    assert str(err_ev.get("utterance_id") or "").startswith("native-")
        finally:
            ui_server.should_exit = True
            await ui_task


@pytest.mark.asyncio
async def test_ui_trace_privacy_default_and_opt_in_atomic_persistence(
    tmp_path: pathlib.Path,
) -> None:
    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    try:
        # 1) Default (trace_verbose=False): zero disk file, raw goal/text/title redacted from memory & WS.
        default_dir = tmp_path / "trace_default"
        ui_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        default_app = create_ui_app(
            ui_cfg, virtual_runtime=True, state_dir=default_dir, trace_verbose=False
        )
        default_hub = default_app.state.mysky_ui_hub
        default_file = default_dir / "latest_trace.jsonl"

        await default_hub.start_goal("Secret goal marker XYZ")
        assert default_hub._task is not None
        await asyncio.wait_for(default_hub._task, timeout=5.0)
        assert not default_file.exists()
        mem_events = default_hub.traces_list()
        assert mem_events[0]["kind"] == "run.start"
        assert "goal" not in mem_events[0]
        assert mem_events[-1]["kind"] == "run.end"
        serialized_default = json.dumps(mem_events, ensure_ascii=False)
        assert "Secret goal marker XYZ" not in serialized_default
        for ev in mem_events:
            assert "window_title" not in ev
            act = ev.get("action")
            if isinstance(act, dict):
                assert "text" not in act
        # GET /api/traces must also keep status minimal (no goal or gateway_url).
        default_client = TestClient(default_app)
        default_headers = {UI_TOKEN_HEADER: default_app.state.mysky_ui_token}
        api_res = default_client.get("/api/traces", headers=default_headers)
        assert api_res.status_code == 200
        api_body = api_res.json()
        assert set(api_body["status"].keys()) == {"active"}
        assert "duplex_mode" not in json.dumps(api_body, ensure_ascii=False)
        assert "Secret goal marker XYZ" not in json.dumps(api_body, ensure_ascii=False)
        assert f":{gw_port}" not in json.dumps(api_body, ensure_ascii=False)
        await default_hub.close()

        # 2) Explicit opt-in (trace_verbose=True): atomic per-run replacement + truthful DELETE failure.
        verbose_dir = tmp_path / "trace_verbose"
        verbose_app = create_ui_app(
            ui_cfg, virtual_runtime=True, state_dir=verbose_dir, trace_verbose=True
        )
        hub = verbose_app.state.mysky_ui_hub
        trace_file = verbose_dir / "latest_trace.jsonl"

        assert not trace_file.exists()
        await hub.start_goal("First goal")
        assert hub._task is not None
        await asyncio.wait_for(hub._task, timeout=5.0)
        assert trace_file.exists()
        run1_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines()]
        assert run1_lines[0]["kind"] == "run.start"
        assert run1_lines[0]["goal"] == "First goal"
        assert run1_lines[-1]["kind"] == "run.end"
        assert any(ev["kind"] == "step.proposal" for ev in run1_lines)
        assert any(ev["kind"] == "step.result" for ev in run1_lines)

        # Starting a new goal atomically replaces the previous file with only the new run's events.
        await hub.start_goal("Second goal")
        assert hub._task is not None
        await asyncio.wait_for(hub._task, timeout=5.0)
        run2_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines()]
        assert run2_lines[0]["kind"] == "run.start"
        assert run2_lines[0]["goal"] == "Second goal"
        assert all(ev["run_id"] == run2_lines[0]["run_id"] for ev in run2_lines)
        assert run2_lines[-1]["kind"] == "run.end"

        # Failed file unlink surfaces HTTP 500 and preserves in-memory traces.
        client = TestClient(verbose_app)
        headers = {UI_TOKEN_HEADER: verbose_app.state.mysky_ui_token}
        with patch.object(pathlib.Path, "unlink", side_effect=OSError("disk busy")):
            fail_resp = client.delete("/api/traces", headers=headers)
            assert fail_resp.status_code == 500
            assert fail_resp.json()["ok"] is False
            assert len(hub.traces_list()) > 0
            assert trace_file.exists()

        # Succeeding DELETE removes latest_trace.jsonl and clears memory.
        ok_resp = client.delete("/api/traces", headers=headers)
        assert ok_resp.status_code == 200
        assert ok_resp.json()["ok"] is True
        assert not trace_file.exists()
        assert hub.traces_list() == []
        await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_observer_ws_never_blocks_hud_disconnect_cancel_or_mutates(
    tmp_path: pathlib.Path,
) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "obs")
    hub = app.state.mysky_ui_hub

    class _MemWs:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    hud_ws = _MemWs()
    obs_ws = _MemWs()
    await hub.register(hud_ws, observer=False)
    await hub.register(obs_ws, observer=True)
    assert hud_ws in hub._clients
    assert obs_ws in hub._observers
    assert obs_ws not in hub._clients

    # Both control and observer receive trace events, but observer NEVER gets goal/notice/gateway_url.
    hub._goal = "Private goal secret"
    await hub.broadcast({"type": "status", "status": hub.status_dict()})
    await hub.broadcast(
        {"type": "notice", "kind": "action", "text": "typed secret text", "ok": True}
    )
    await hub.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Private goal secret"})
    assert any(m.get("type") == "trace.event" for m in obs_ws.sent)
    assert any(m.get("type") == "trace.event" for m in hud_ws.sent)
    assert not any(m.get("type") == "notice" for m in obs_ws.sent)
    obs_dump = json.dumps(obs_ws.sent, ensure_ascii=False)
    assert "Private goal secret" not in obs_dump
    assert "typed secret text" not in obs_dump
    assert "gateway_url" not in obs_dump

    # Two verbose hubs sharing a state_dir: stale Hub A cannot overwrite Hub B's run or recreate cleared file.
    shared_dir = tmp_path / "shared_trace_owners"
    app_a = create_ui_app(
        AppSettings(), virtual_runtime=True, state_dir=shared_dir, trace_verbose=True
    )
    app_b = create_ui_app(
        AppSettings(), virtual_runtime=True, state_dir=shared_dir, trace_verbose=True
    )
    hub_a = app_a.state.mysky_ui_hub
    hub_b = app_b.state.mysky_ui_hub
    shared_file = shared_dir / "latest_trace.jsonl"

    await hub_a.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Goal A"})
    await hub_b.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Goal B"})
    await hub_a.record_trace_async({"kind": "step.result", "run_id": 1, "step": 1, "ok": True})
    lines_after_b = [json.loads(ln) for ln in shared_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines_after_b) == 1
    assert lines_after_b[0]["goal"] == "Goal B"

    await hub_a.record_trace_async({"kind": "run.start", "run_id": 2, "goal": "Goal A2"})
    await hub_b.clear_traces()
    assert not shared_file.exists()
    await hub_a.record_trace_async({"kind": "step.result", "run_id": 2, "step": 1, "ok": True})
    assert not shared_file.exists()
    await hub_a.close()
    await hub_b.close()

    # Disconnecting the HUD control client MUST cancel active work even while observer remains connected.
    cancelled = asyncio.Event()

    async def _worker() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    hub._state = "running"
    hub._run_id = 1
    hub._task = asyncio.create_task(_worker())
    await asyncio.sleep(0)

    hub.unregister(hud_ws)
    await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    assert obs_ws in hub._observers
    assert hub._state == "idle"

    # Observer disconnect leaves clean state; endpoint rejects control commands from role=observer.
    hub.unregister(obs_ws)
    assert not hub._observers
    run_id_before = hub._run_id
    client = TestClient(app)
    token = app.state.mysky_ui_token
    with client.websocket_connect("/ws/hud?role=observer", headers={UI_TOKEN_HEADER: token}) as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        ws.send_json({"type": "task.start", "goal": "ignored by observer"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        assert hub._run_id == run_id_before
        assert hub._task is None
    await hub.close()


@pytest.mark.asyncio
async def test_run_worker_locks_outcome_when_cancelled_during_outcome_broadcast(
    tmp_path: pathlib.Path,
) -> None:
    """Cancellation during outcome broadcast must not diverge recorder JSONL vs trace run.end."""
    from types import SimpleNamespace

    from mysky.ui_server import _SessionRecorder

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path)
    hub = app.state.mysky_ui_hub
    recorder = _SessionRecorder(tmp_path, run_id=1, goal_len=4)

    class _DoneController:
        def __init__(self) -> None:
            self.cancelled = False

        async def run_goal(self, goal: str, *, gateway_url: str) -> Any:
            return SimpleNamespace(completed=True, steps=2, reason="done")

        def cancel(self) -> None:
            self.cancelled = True

    ctrl = _DoneController()
    hub._run_id = 1
    hub._state = "running"
    hub._controller = ctrl
    ready = asyncio.Event()
    ready.set()

    async def _cancel_on_outcome(summary: Any, last_ask: list[str]) -> None:
        raise asyncio.CancelledError

    with (
        patch.object(hub, "_broadcast_run_outcome", side_effect=_cancel_on_outcome),
        pytest.raises(asyncio.CancelledError),
    ):
        await hub._run_worker(
            1,
            ctrl,  # type: ignore[arg-type]
            "test",
            hub._store.get(),
            ready,
            None,
            [],
            recorder,
        )

    assert ctrl.cancelled is False
    rec_rows = [json.loads(line) for line in recorder.path.read_text("utf-8").splitlines()]
    rec_ends = [r for r in rec_rows if r.get("event") == "run.end"]
    assert len(rec_ends) == 1
    assert rec_ends[0]["completed"] is True
    assert rec_ends[0]["reason_code"] == "completed"

    trace_ends = [ev for ev in hub.traces_list() if ev.get("kind") == "run.end"]
    assert len(trace_ends) == 1
    assert trace_ends[0]["completed"] is True
    assert trace_ends[0]["reason"] == "completed"
    await hub.close()


def test_overlay_static_page_route_served(tmp_path: pathlib.Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "overlay.html").write_text(
        "<!doctype html><html><body><div id='root'>overlay</div></body></html>",
        encoding="utf-8",
    )
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state",
        dist_dir=dist_dir,
    )
    with TestClient(app) as client:
        resp = client.get("/overlay.html")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "overlay" in resp.text


@pytest.mark.asyncio
async def test_ui_local_voice_channel_streams_without_upstream_gateway(
    tmp_path: pathlib.Path,
) -> None:
    import socket
    from dataclasses import replace

    # Reserve and immediately release an ephemeral loopback port to guarantee zero upstream listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=250),
    )
    app = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_ok",
        ui_token="tok-local",
        local_asr=MockASRBackend(["打开", "打开浏览器"]),
    )
    cur = app.state.mysky_ui_store.get()
    app.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur.revision, voice_channel="local")
    )

    with TestClient(app) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-local"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["asr_mode"] == "local"
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 250})
            pcm = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"type": "flush"})
            msgs: list[dict[str, Any]] = []
            for _ in range(5):
                ev = ws.receive_json()
                msgs.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        types = [m["type"] for m in msgs]
        assert "speech_start" in types
        assert "transcript.partial" in types
        assert msgs[-1]["type"] == "transcript.final"
        assert msgs[-1]["text"] == "打开浏览器"

    # Missing model directory surfaces an explicit audio.error rather than hanging or crashing.
    missing_cfg = replace(
        cfg,
        audio=replace(cfg.audio, local_asr_model_dir=str(tmp_path / "missing_models")),
    )
    app_missing = create_ui_app(
        missing_cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_missing",
        ui_token="tok-missing",
    )
    cur2 = app_missing.state.mysky_ui_store.get()
    app_missing.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur2.revision, voice_channel="local")
    )
    with TestClient(app_missing) as client:
        tk2 = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-missing"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk2}"],
        ) as ws:
            err = ws.receive_json()
            assert err["type"] == "audio.error"
            assert err.get("detail")


@pytest.mark.asyncio
async def test_ui_local_asr_prewarm_on_settings_switch_clean_close_and_error_redaction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[Any] = []

    class _FakeLocalBackend:
        def __init__(self, **_kwargs: Any) -> None:
            self.ready = False
            self.closed = False
            created.append(self)

        async def ensure_ready(self) -> None:
            self.ready = True

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            return "ok" if pcm16 else ""

        async def close(self) -> None:
            self.closed = True

    # Default voice_channel="local" automatically prewarms on lifespan startup and closes cleanly.
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    app_default = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_prewarm_default",
        ui_token="tok-prewarm-default",
    )
    with (
        patch("mysky.ui_server.SenseVoiceLocalASRBackend", _FakeLocalBackend),
        TestClient(app_default),
    ):
        for _ in range(50):
            if created and created[0].ready:
                break
            await asyncio.sleep(0.01)
        assert len(created) == 1
        assert created[0].ready is True
    assert created[0].closed is True
    assert app_default.state.mysky_ui_hub._local_asr is None

    # Starting in gateway mode skips startup prewarm, then switching to local triggers prewarm.
    created.clear()
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "gateway")
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_prewarm",
        ui_token="tok-prewarm",
    )
    with (
        patch("mysky.ui_server.SenseVoiceLocalASRBackend", _FakeLocalBackend),
        TestClient(app) as client,
    ):
        assert created == []
        rev = app.state.mysky_ui_store.get().revision
        resp = client.put(
            "/api/settings",
            headers=_auth_headers(app),
            json={"expected_revision": rev, "voice_channel": "local"},
        )
        assert resp.status_code == 200
        assert resp.json()["voice_channel"] == "local"
        # Wait briefly for background prewarm task to finish on the portal loop.
        for _ in range(50):
            if created and created[0].ready:
                break
            await asyncio.sleep(0.01)
        assert len(created) == 1
        assert created[0].ready is True
    # Lifespan exit closes hub and tears down cached local ASR backend cleanly.
    assert created[0].closed is True
    assert app.state.mysky_ui_hub._local_asr is None

    # In-flight prewarm cancelled during hub.close() must still close backend without leaking.
    started = asyncio.Event()
    never_set = asyncio.Event()
    inflight_backends: list[Any] = []

    class _SlowLocalBackend:
        def __init__(self, **_kwargs: Any) -> None:
            self.closed = False
            inflight_backends.append(self)

        async def ensure_ready(self) -> None:
            started.set()
            await never_set.wait()

        async def close(self) -> None:
            self.closed = True

    app2 = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_close",
        ui_token="tok-close",
    )
    hub2 = app2.state.mysky_ui_hub
    with patch("mysky.ui_server.SenseVoiceLocalASRBackend", _SlowLocalBackend):
        hub2.prewarm_local_asr_background()
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await hub2.close()
    assert len(inflight_backends) == 1
    assert inflight_backends[0].closed is True
    assert hub2._local_asr is None
    assert hub2._prewarm_task is None
    with pytest.raises(RuntimeError, match="UI hub is closed"):
        await hub2.get_local_asr()

    # Unexpected internal exceptions over /ws/hud-audio redact host paths.
    app3 = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_redact",
        ui_token="tok-redact",
    )
    cur3 = app3.state.mysky_ui_store.get()
    app3.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur3.revision, voice_channel="local")
    )

    async def _fail_with_path() -> Any:
        raise OSError("cannot read /secret/private/dir/model.int8.onnx")

    with (
        patch.object(app3.state.mysky_ui_hub, "get_local_asr", side_effect=_fail_with_path),
        TestClient(app3) as client,
    ):
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-redact"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            err = ws.receive_json()
            assert err["type"] == "audio.error"
            assert "/secret/private/dir" not in err["detail"]
            assert "本机语音识别未就绪" in err["detail"]


def test_doctor_checks_local_asr_status_and_conditional_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import mysky.runtime.desktop as desktop_mod

    seen_dirs: list[str] = []
    custom_model_dir = str(tmp_path / "custom-sensevoice")

    def _probe_unready(model_dir: str = "") -> tuple[bool, str]:
        seen_dirs.append(model_dir)
        return False, "未找到本机 SenseVoice 模型文件"

    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(desktop_mod, "_has_module", lambda _name: True)
    monkeypatch.setattr(desktop_mod.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("MYSKY_LOCAL_ASR_MODEL_DIR", custom_model_dir)
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.setattr(desktop_mod, "probe_local_asr_status", _probe_unready)

    # Default (unset MYSKY_VOICE_CHANNEL) now resolves to "local" and warns when unready.
    rep_default = desktop_mod.doctor_checks()
    assert rep_default["local_asr_ready"] is False
    assert rep_default["local_asr_detail"] == "未找到本机 SenseVoice 模型文件"
    assert seen_dirs == [custom_model_dir]
    assert any("local ASR not ready" in w for w in rep_default["warnings"])

    # Explicit gateway or off mode suppresses local ASR readiness warnings.
    for non_local in ("gateway", "off"):
        monkeypatch.setenv("MYSKY_VOICE_CHANNEL", non_local)
        rep_non_local = desktop_mod.doctor_checks()
        assert rep_non_local["local_asr_ready"] is False
        assert not any("local ASR" in w for w in rep_non_local["warnings"])

    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "local")
    rep_local_unready = desktop_mod.doctor_checks()
    assert rep_local_unready["local_asr_ready"] is False
    assert any("local ASR not ready" in w for w in rep_local_unready["warnings"])

    def _probe_ready(_dir: str = "") -> tuple[bool, str]:
        return True, "files_present_unverified"

    monkeypatch.setattr(desktop_mod, "probe_local_asr_status", _probe_ready)
    monkeypatch.setenv("MYSKY_AUDIO_SAMPLE_RATE", "invalid-int")
    rep_local_ready = desktop_mod.doctor_checks()
    assert rep_local_ready["local_asr_ready"] is True
    assert rep_local_ready["local_asr_files_present"] is True
    assert rep_local_ready["local_asr_verified"] is False
    assert rep_local_ready["local_asr_detail"] == "files_present_unverified"
    assert not any("local ASR" in w for w in rep_local_ready["warnings"])

    # sherpa_onnx_installed=False must override local_asr_ready so fields never contradict.
    monkeypatch.setattr(desktop_mod, "_has_module", lambda name: name != "sherpa_onnx")
    rep_inconsistent = desktop_mod.doctor_checks()
    assert rep_inconsistent["sherpa_onnx_installed"] is False
    assert rep_inconsistent["local_asr_ready"] is False
    assert rep_inconsistent["local_asr_files_present"] is False
    assert rep_inconsistent["local_asr_verified"] is False
    assert "sherpa-onnx" in rep_inconsistent["local_asr_detail"]
    assert any("local ASR not ready" in w for w in rep_inconsistent["warnings"])


def test_ui_local_asr_e2e_barge_in_partial_flush_and_reset_drops_queued_final(
    tmp_path: pathlib.Path,
) -> None:
    import socket
    import threading

    from mysky.audio import ASRBackend

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=250),
    )

    # Part 1: active=True barge-in, streaming partial, and graceful mic-off flush.
    app1 = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_barge_in",
        ui_token="tok-e2e-1",
        local_asr=MockASRBackend(["打开", "打开设置"]),
    )
    cur1 = app1.state.mysky_ui_store.get()
    app1.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur1.revision, voice_channel="local")
    )
    pcm_500ms = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()
    with TestClient(app1) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-e2e-1"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["asr_mode"] == "local"
            ws.send_json({"type": "state", "active": True, "partial_interval_ms": 250})
            ws.send_bytes(pcm_500ms)
            ws.send_json({"type": "flush"})
            msgs: list[dict[str, Any]] = []
            for _ in range(8):
                ev = ws.receive_json()
                msgs.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        types = [m["type"] for m in msgs]
        assert "barge_in" in types
        assert "transcript.partial" in types
        assert msgs[-1]["type"] == "transcript.final"
        assert msgs[-1]["reason"] == "flush"
        assert msgs[-1]["text"] == "打开设置"

    # Part 2: reset drops both in-flight and queued pre-reset finals while delivering post-reset.
    first_started = threading.Event()
    release_first = threading.Event()
    asr_calls: list[int] = []

    class _BlockingLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            idx = len(asr_calls)
            asr_calls.append(len(pcm16))
            if idx == 0:
                first_started.set()
                while not release_first.is_set():
                    await asyncio.sleep(0.005)
                return "stale-inflight"
            return "post-reset-final"

    app2 = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_reset",
        ui_token="tok-e2e-2",
        local_asr=_BlockingLocalASR(),
    )
    cur2 = app2.state.mysky_ui_store.get()
    app2.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur2.revision, voice_channel="local")
    )
    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
    with TestClient(app2) as client:
        tk2 = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-e2e-2"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk2}"],
        ) as ws:
            assert ws.receive_json()["type"] == "audio.ready"
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 0})
            # Utterance 1 blocks in-flight inside ASR.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            assert first_started.wait(timeout=2.0)
            # Utterance 2 is queued behind Utterance 1, then reset invalidates both.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "reset", "speech_dropped": False})
            # Send clean silence + Utterance 3; receiving speech_start(3) proves reset ran first.
            ws.send_bytes(bytes(4 * 1024) + pcm_300ms)
            received: list[dict[str, Any]] = []
            while True:
                ev = ws.receive_json()
                received.append(ev)
                if ev.get("type") == "speech_start" and ev.get("utterance_id") == 3:
                    break
            release_first.set()
            ws.send_json({"type": "flush"})
            while True:
                ev = ws.receive_json()
                received.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        finals = [m for m in received if m.get("type") == "transcript.final"]
        assert len(finals) == 1
        assert finals[0]["utterance_id"] == 3
        assert finals[0]["text"] == "post-reset-final"
        assert finals[0]["audio_incomplete"] is False
        # Utterance 2 was drained from _final_queue before ever calling ASR.
        assert len(asr_calls) == 2


def test_audio_ws_flush_ack_in_local_and_gateway_modes(tmp_path: pathlib.Path) -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=0),
    )
    app_local = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_flush_ack",
        ui_token="tok-flush-ack",
        local_asr=MockASRBackend(["第一句", "第二句", "第三句"]),
    )
    cur = app_local.state.mysky_ui_store.get()
    app_local.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur.revision, voice_channel="local")
    )
    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
    silence_800ms = bytes(26 * 1024)

    with TestClient(app_local) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-flush-ack"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["flush_ack"] is True

            # 1. Silent flush with ack=true replies immediately with audio.flushed.
            ws.send_json({"type": "flush", "ack": True})
            assert ws.receive_json() == {"type": "audio.flushed"}

            # 2. Multi-utterance followed by flush(ack=True) emits finals then audio.flushed last.
            ws.send_bytes(pcm_300ms + silence_800ms + pcm_300ms)
            ws.send_json({"type": "flush", "ack": True})
            ev_list: list[dict[str, Any]] = []
            while True:
                ev = ws.receive_json()
                ev_list.append(ev)
                if ev.get("type") == "audio.flushed":
                    break
            finals = [m for m in ev_list if m.get("type") == "transcript.final"]
            assert [m["text"] for m in finals] == ["第一句", "第二句"]
            assert ev_list[-1] == {"type": "audio.flushed"}

            # 3. Plain flush without ack=true does NOT emit audio.flushed.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            assert ws.receive_json()["type"] == "speech_start"
            fin3 = ws.receive_json()
            assert fin3["type"] == "transcript.final"
            assert fin3["text"] == "第三句"
            ws.send_json({"type": "flush", "ack": True})
            assert ws.receive_json() == {"type": "audio.flushed"}

    # 4. Gateway /ws/audio also honors flush(ack=True) without altering plain flush.
    gw_app = create_gateway_app(
        cfg,
        planner=ScriptedPlanner([]),
        asr=MockASRBackend(["网关句一", "网关句二"]),
    )
    with TestClient(gw_app) as client, client.websocket_connect("/ws/audio") as ws:
        ws.send_bytes(pcm_300ms)
        ws.send_json({"type": "flush", "ack": True})
        assert ws.receive_json()["type"] == "speech_start"
        gw_fin1 = ws.receive_json()
        assert gw_fin1["type"] == "transcript.final"
        assert gw_fin1["text"] == "网关句一"
        assert ws.receive_json() == {"type": "audio.flushed"}

        ws.send_bytes(pcm_300ms)
        ws.send_json({"type": "flush"})
        assert ws.receive_json()["type"] == "speech_start"
        gw_fin2 = ws.receive_json()
        assert gw_fin2["type"] == "transcript.final"
        assert gw_fin2["text"] == "网关句二"
        ws.send_json({"type": "flush", "ack": True})
        assert ws.receive_json() == {"type": "audio.flushed"}


@pytest.mark.asyncio
async def test_ui_barge_in_hold_prevents_controller_auto_resume_and_isolates_run_id(
    tmp_path: pathlib.Path,
) -> None:
    import websockets

    from mysky.audio import ASRBackend
    from mysky.client.controller import MySkyController
    from mysky.ui_server import (
        _handle_hud_ws_message,
        _run_local_asr_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    turn_reached = asyncio.Event()
    barge_in_acked = asyncio.Event()
    resumes_seen: list[dict[str, Any]] = []
    steers_seen: list[dict[str, Any]] = []

    async def _hold_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "hold-test-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                    "native_audio_stream": False,
                }
            )
        )
        seq = 0
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                barge_in_acked.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resumes_seen.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                steers_seen.append(msg)
                steered = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                if not steered:
                    turn_reached.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                else:
                    act = {"action": "done", "reason": "explicit_steer_ok"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"act-{seq}",
                            "action": act,
                        }
                    )
                )

    class _DummyHudWs:
        async def send_json(self, _payload: dict[str, Any]) -> None:
            return None

    class _FailingLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            raise RuntimeError("synthetic local asr crash")

    class _FakeAudioWs:
        def __init__(self, incoming: list[dict[str, Any]]) -> None:
            self._incoming = list(incoming)
            self.sent: list[dict[str, Any]] = []
            self.error_sent = asyncio.Event()

        async def receive(self) -> dict[str, Any]:
            if self._incoming:
                return self._incoming.pop(0)
            await self.error_sent.wait()
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)
            if payload.get("type") == "transcript.error":
                self.error_sent.set()

    async with websockets.serve(_hold_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        rt = VirtualDesktopRuntime()
        cfg = replace(
            AppSettings(),
            gateway_url=f"ws://127.0.0.1:{port}/ws/session",
            audio=replace(AppSettings().audio, partial_interval_ms=0),
        )
        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=tmp_path / "state_barge_hold",
            ui_token="tok-hold",
            local_asr=_FailingLocalASR(),
        )
        hub = app.state.mysky_ui_hub
        ctx = _UiAppContext(
            store=app.state.mysky_ui_store,
            hub=hub,
            tickets=_WsTicketStore(),
            ui_token="tok-hold",
            instance_id="inst-hold",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )
        with patch.object(MySkyController, "_BARGE_IN_AUTO_RESUME_S", 0.15):
            # 1. Explicit task.barge_in_hold prevents auto-resume past timeout; stale run_id ignored.
            assert await hub.start_goal("test hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)

            assert await hub.hold_barge_in(run_id=hub._run_id + 99, reason="error") is False
            assert not await hub.hold_barge_in(run_id=None, reason="error", require_run_id=True)
            ctrl = hub._controller
            assert ctrl is not None
            assert ctrl._active_token is not None
            assert ctrl._active_token.is_barge_in_held() is False

            # Malformed / unscoped external WS hold messages MUST be rejected.
            for bad_msg in (
                {"type": "task.barge_in_hold", "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": None, "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": False, "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": "0", "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": str(hub._run_id), "reason": "speech"},
            ):
                await _handle_hud_ws_message(
                    _DummyHudWs(),  # type: ignore[arg-type]
                    ctx,
                    bad_msg,
                )
            assert ctrl._active_token.is_barge_in_held() is False

            # Exact integer run_id with reason="speech" holds pause past timeout until steer.
            await _handle_hud_ws_message(
                _DummyHudWs(),  # type: ignore[arg-type]
                ctx,
                {"type": "task.barge_in_hold", "run_id": hub._run_id, "reason": "speech"},
            )
            assert ctrl._active_token.is_barge_in_held() is True

            await asyncio.sleep(0.4)
            assert hub._state == "running"
            assert hub._barge_in is True
            assert resumes_seen == []
            assert rt.buttons[0].clicked_count == 0

            run_task = hub._task
            assert run_task is not None
            assert await hub.steer_goal("继续并完成") is True
            await asyncio.wait_for(run_task, timeout=3.0)
            assert resumes_seen == []
            assert len(steers_seen) == 1

            # 1b. Without valid integer run_id hold, controller STILL auto-resumes after timeout.
            turn_reached.clear()
            barge_in_acked.clear()
            assert await hub.start_goal("test auto resume on invalid hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)
            await _handle_hud_ws_message(
                _DummyHudWs(),  # type: ignore[arg-type]
                ctx,
                {"type": "task.barge_in_hold", "run_id": "1", "reason": "speech"},
            )
            for _ in range(40):
                if resumes_seen:
                    break
                await asyncio.sleep(0.02)
            assert len(resumes_seen) == 1
            resumes_seen.clear()
            await hub.stop_goal("test_auto_resume_done")

            # 2. Local transcript.error automatically holds barge-in pause even without HUD WS msg.
            turn_reached.clear()
            barge_in_acked.clear()
            assert await hub.start_goal("test local transcript error hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)

            pcm_300ms = (
                (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
            )
            state_pkt = json.dumps({"type": "state", "active": True})
            fake_audio_ws = _FakeAudioWs(
                [
                    {"type": "websocket.receive", "text": state_pkt},
                    {"type": "websocket.receive", "bytes": pcm_300ms},
                    {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
                ]
            )
            await _run_local_asr_loop(
                fake_audio_ws,  # type: ignore[arg-type]
                asyncio.Lock(),
                ctx,
            )
            assert any(m.get("type") == "transcript.error" for m in fake_audio_ws.sent)
            await asyncio.sleep(0.4)
            assert hub._state == "running"
            assert hub._barge_in is True
            assert resumes_seen == []
            assert rt.buttons[0].clicked_count == 0
            await hub.stop_goal("test_done")
            await hub.close()


@pytest.mark.asyncio
async def test_ui_defaults_local_voice_ax_tree_off_and_live_hot_switches(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.client.controller import MySkyController
    from mysky.config import AxTreeSettings
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner

    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.delenv("MYSKY_AX_TREE_ENABLED", raising=False)
    monkeypatch.delenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", raising=False)

    # 1. Defaults: voice_channel="local", use_ax_tree=False on UiSettings & AppSettings;
    #    gateway accepts optional client AX trees by default so Settings hot-switch works.
    default_ax = AxTreeSettings()
    assert default_ax.enabled is False
    assert default_ax.gateway_accept is True
    default_ui = UiSettings()
    assert default_ui.voice_channel == "local"
    assert default_ui.use_ax_tree is False

    app_cfg_default = AppSettings.from_env()
    assert app_cfg_default.ax_tree.enabled is False
    assert app_cfg_default.ax_tree.gateway_accept is True
    from_app = UiSettings.from_app_settings(app_cfg_default)
    assert from_app.voice_channel == "local"
    assert from_app.use_ax_tree is False
    assert from_app.to_app_settings(app_cfg_default).ax_tree.enabled is False

    # Env overrides still take effect cleanly.
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "gateway")
    monkeypatch.setenv("MYSKY_AX_TREE_ENABLED", "1")
    monkeypatch.setenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", "0")
    app_cfg_override = AppSettings.from_env()
    assert app_cfg_override.ax_tree.gateway_accept is False
    from_env_override = UiSettings.from_app_settings(app_cfg_override)
    assert from_env_override.voice_channel == "gateway"
    assert from_env_override.use_ax_tree is True
    assert from_env_override.to_app_settings(app_cfg_default).ax_tree.enabled is True
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.delenv("MYSKY_AX_TREE_ENABLED", raising=False)
    monkeypatch.delenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", raising=False)

    # 2. Settings API persists & hot-switches use_ax_tree on an active controller mid-run
    #    and switches voice_channel ("local" <-> "gateway" <-> "off") with zero restart.
    seen_ax: list[str] = []
    step1_done = asyncio.Event()
    step2_allow = asyncio.Event()
    step2_done = asyncio.Event()
    step3_allow = asyncio.Event()

    class _HotTogglePlanner(VisionPlanner):
        model_name = "hot-toggle-ax"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_ax.append(ctx.frame.ax_tree)
            if ctx.step == 1:
                step1_done.set()
                await asyncio.wait_for(step2_allow.wait(), timeout=3.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            if ctx.step == 2:
                step2_done.set()
                await asyncio.wait_for(step3_allow.wait(), timeout=3.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="hot_switch_verified"),
                latency_ms=1.0,
                model=self.model_name,
            )

    # Default gateway (`AxTreeSettings()` with `enabled=False`, `gateway_accept=True`) accepts
    # client opt-in AX trees immediately when toggled on in Settings, with zero server config.
    gw_cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_HotTogglePlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    try:
        state_dir = tmp_path / "hot_switch_state"
        ui_cfg = replace(
            AppSettings(),
            gateway=replace(AppSettings().gateway, max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            state_dir=state_dir,
            ui_token="tok-hot",
            local_asr=MockASRBackend(["ok"]),
        )
        hub = ui_app.state.mysky_ui_hub
        store = ui_app.state.mysky_ui_store
        assert store.get().voice_channel == "local"
        assert store.get().use_ax_tree is False

        # Live controller mid-run toggle: Step 1 (OFF) -> Step 2 (ON) -> Step 3 (OFF).
        assert await hub.start_goal("Verify AX hot switch") is True
        await asyncio.wait_for(step1_done.wait(), timeout=3.0)
        active_ctrl = hub._controller
        assert isinstance(active_ctrl, MySkyController)
        assert active_ctrl.ax_tree_enabled is False

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ui_app),
            base_url="http://127.0.0.1:8000",
            headers={UI_TOKEN_HEADER: "tok-hot"},
            trust_env=False,
        ) as client:
            r1 = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": True},
            )
            assert r1.status_code == 200
            assert r1.json()["use_ax_tree"] is True
            assert active_ctrl.ax_tree_enabled is True
            step2_allow.set()

            await asyncio.wait_for(step2_done.wait(), timeout=3.0)
            r2 = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": False},
            )
            assert r2.status_code == 200
            assert r2.json()["use_ax_tree"] is False
            assert active_ctrl.ax_tree_enabled is False
            step3_allow.set()

            run_task = hub._task
            assert run_task is not None
            await asyncio.wait_for(run_task, timeout=3.0)

            assert len(seen_ax) == 3
            assert seen_ax[0] == ""
            assert '[e1] button "CONFIRM (1)" @(500,500)' in seen_ax[1]
            assert seen_ax[2] == ""

            # Persistence check for use_ax_tree=True across reload.
            r_persist = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": True},
            )
            assert r_persist.status_code == 200
            reloaded = UiSettingsStore(state_dir, UiSettings.from_app_settings(ui_cfg)).get()
            assert reloaded.use_ax_tree is True

            # Hot-switch voice_channel across all 3 values cleanly without restart.
            for ch in ("gateway", "off", "local"):
                rch = await client.put(
                    "/api/settings",
                    json={"expected_revision": store.get().revision, "voice_channel": ch},
                )
                assert rch.status_code == 200
                assert rch.json()["voice_channel"] == ch
                assert store.get().voice_channel == ch
        await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_audio_relay_handover_preserves_state_controls_across_native_transitions(
    tmp_path: pathlib.Path,
) -> None:
    """Issue #28: _relay_audio_streams preserves state across native <-> non-native handovers."""
    from mysky.audio import AudioGatePipeline
    from mysky.ui_server import (
        _apply_local_audio_control,
        _relay_audio_streams,
        _UiAppContext,
        _WsTicketStore,
    )

    # 600 Hz moderate tone: RMS ~= 0.0145 (passes tts_active=False >= 0.012, suppressed by tts_active=True >= 0.0162).
    tone_t = np.arange(6000) / 16000
    moderate_pcm = (np.sin(2 * np.pi * 600 * tone_t) * 680).astype("<i2").tobytes()
    loud_pcm = (np.sin(2 * np.pi * 600 * tone_t) * 6500).astype("<i2").tobytes()

    class _ScriptedClientWs:
        def __init__(self, steps: list[Any]) -> None:
            self._steps = list(steps)
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any]:
            while self._steps:
                nxt = self._steps.pop(0)
                if callable(nxt):
                    nxt()
                    continue
                return nxt
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    class _CaptureUpstream:
        def __init__(self) -> None:
            self.sent: list[bytes | str] = []
            self._done = asyncio.Event()

        async def send(self, payload: bytes | str) -> None:
            self.sent.append(payload)

        def __aiter__(self) -> _CaptureUpstream:
            return self

        async def __anext__(self) -> str:
            await self._done.wait()
            raise StopAsyncIteration

    def _make_ctx(name: str) -> _UiAppContext:
        app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / name)
        return _UiAppContext(
            store=app.state.mysky_ui_store,
            hub=app.state.mysky_ui_hub,
            tickets=_WsTicketStore(),
            ui_token="tok-relay",
            instance_id=f"inst-{name}",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )

    # Case 1: Entering native mode replays last_state_ctrl (tts_active + partial_interval_ms) into local_gate.
    ctx1 = _make_ctx("case1")
    native_flag1 = [False]
    created_gates1: list[AudioGatePipeline] = []
    orig_gate_cls = AudioGatePipeline

    def _spy_gate(*args: Any, **kwargs: Any) -> AudioGatePipeline:
        g = orig_gate_cls(*args, **kwargs)
        created_gates1.append(g)
        return g

    state_tts_on = {"type": "state", "active": True, "tts_active": True, "partial_interval_ms": 250}
    ws1 = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_tts_on)},
            lambda: native_flag1.__setitem__(0, True),
            {"type": "websocket.receive", "bytes": moderate_pcm},
        ]
    )
    up1 = _CaptureUpstream()
    with (
        patch.object(ctx1.hub, "native_audio_active", side_effect=lambda: native_flag1[0]),
        patch.object(ctx1.hub, "barge_in", return_value=True),
        patch("mysky.ui_server.AudioGatePipeline", side_effect=_spy_gate),
    ):
        await _relay_audio_streams(
            ws1,  # type: ignore[arg-type]
            up1,
            ctx=ctx1,
            send_lock=asyncio.Lock(),
        )
    assert len(created_gates1) == 1
    assert created_gates1[0].active is True
    assert created_gates1[0].tts_active is True
    assert created_gates1[0].partial_interval_ms == 250
    # Moderate speech was suppressed by replayed tts_active=True (no false barge_in).
    assert not any(ev.get("type") in {"speech_start", "barge_in"} for ev in ws1.sent)

    # Case 2: Leaving native mode with PCM-first replays unsynced last_state_ctrl strictly before leftover PCM.
    ctx2 = _make_ctx("case2")
    native_flag2 = [True]
    state_native_changed = {
        "type": "state",
        "active": False,
        "tts_active": False,
        "partial_interval_ms": 300,
    }
    ws2 = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_native_changed)},
            {"type": "websocket.receive", "bytes": loud_pcm},
            lambda: native_flag2.__setitem__(0, False),
            {"type": "websocket.receive", "bytes": moderate_pcm},
        ]
    )
    up2 = _CaptureUpstream()
    with (
        patch.object(ctx2.hub, "native_audio_active", side_effect=lambda: native_flag2[0]),
        patch.object(ctx2.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws2,  # type: ignore[arg-type]
            up2,
            ctx=ctx2,
            send_lock=asyncio.Lock(),
        )
    state_indices2 = [
        idx
        for idx, item in enumerate(up2.sent)
        if isinstance(item, str) and json.loads(item) == state_native_changed
    ]
    pcm_indices2 = [idx for idx, item in enumerate(up2.sent) if isinstance(item, bytes)]
    assert len(state_indices2) == 1
    assert len(pcm_indices2) >= 2  # flushed leftover PCM + arriving PCM
    assert state_indices2[0] < pcm_indices2[0]

    # Case 3: Leaving native mode with state-first sends arriving state ONCE strictly before leftover PCM,
    # and a real upstream AudioGatePipeline captures the moderate leftover speech under tts_active=False.
    ctx3 = _make_ctx("case3")
    native_flag3 = [False]
    state_idle_clear = {"type": "state", "active": False, "tts_active": False}
    ws3 = _ScriptedClientWs(
        [
            {
                "type": "websocket.receive",
                "text": json.dumps({"type": "state", "active": True, "tts_active": True}),
            },
            lambda: native_flag3.__setitem__(0, True),
            {
                "type": "websocket.receive",
                "text": json.dumps({"type": "state", "active": True, "tts_active": False}),
            },
            {"type": "websocket.receive", "bytes": moderate_pcm},
            lambda: native_flag3.__setitem__(0, False),
            {"type": "websocket.receive", "text": json.dumps(state_idle_clear)},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up3 = _CaptureUpstream()
    with (
        patch.object(ctx3.hub, "native_audio_active", side_effect=lambda: native_flag3[0]),
        patch.object(ctx3.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws3,  # type: ignore[arg-type]
            up3,
            ctx=ctx3,
            send_lock=asyncio.Lock(),
        )
    idle_state_indices3 = [
        idx
        for idx, item in enumerate(up3.sent)
        if isinstance(item, str) and json.loads(item) == state_idle_clear
    ]
    pcm_indices3 = [idx for idx, item in enumerate(up3.sent) if isinstance(item, bytes)]
    assert len(idle_state_indices3) == 1, f"arriving state duplicated or missing: {up3.sent}"
    assert len(pcm_indices3) == 1
    assert idle_state_indices3[0] < pcm_indices3[0]

    # Replay exact upstream wire sequence into a real AudioGatePipeline to prove no stale tts_active suppression.
    upstream_gate = AudioGatePipeline(settings=ctx3.hub.audio_settings)
    upstream_events: list[Any] = []
    for item in up3.sent:
        if isinstance(item, str):
            upstream_events.extend(_apply_local_audio_control(upstream_gate, json.loads(item)))
        else:
            upstream_events.extend(upstream_gate.push_pcm16(item))
    utterance_ends = [ev for ev in upstream_events if ev.kind == "utterance_end" and ev.pcm16]
    assert len(utterance_ends) == 1

    # Case 4: Unsubmitted native fallback replays unsynced last_state_ctrl before ev.pcm16 + flush.
    ctx4 = _make_ctx("case4")
    state_fallback = {
        "type": "state",
        "active": False,
        "tts_active": False,
        "partial_interval_ms": 350,
    }
    ws4 = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_fallback)},
            {"type": "websocket.receive", "bytes": loud_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up4 = _CaptureUpstream()
    with (
        patch.object(ctx4.hub, "native_audio_active", return_value=True),
        patch.object(ctx4.hub, "barge_in", return_value=True),
        patch.object(ctx4.hub, "submit_native_audio", return_value=False),
    ):
        await _relay_audio_streams(
            ws4,  # type: ignore[arg-type]
            up4,
            ctx=ctx4,
            send_lock=asyncio.Lock(),
        )
    fb_state_indices = [
        idx
        for idx, item in enumerate(up4.sent)
        if isinstance(item, str) and json.loads(item) == state_fallback
    ]
    fb_pcm_indices = [idx for idx, item in enumerate(up4.sent) if isinstance(item, bytes)]
    fb_flush_indices = [
        idx
        for idx, item in enumerate(up4.sent)
        if isinstance(item, str) and json.loads(item) == {"type": "flush"}
    ]
    assert len(fb_state_indices) == 1
    assert len(fb_pcm_indices) == 1
    assert len(fb_flush_indices) == 1
    assert fb_state_indices[0] < fb_pcm_indices[0] < fb_flush_indices[0]


@pytest.mark.asyncio
async def test_ui_hub_reports_executed_steps_on_cancel_and_unexpected_exception(
    tmp_path: pathlib.Path,
) -> None:
    """Issue #29: trace run.end and SessionRecorder JSONL both record executed steps on cancel/error."""
    from mysky.protocol import ExecutionReceipt

    state_dir = tmp_path / "issue29_state"
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    hub = app.state.mysky_ui_hub
    store = app.state.mysky_ui_store
    store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))

    # Case A: Run cancelled via stop_goal() after 2 steps.
    two_steps_done = asyncio.Event()
    never_finish = asyncio.Event()

    class _CancelAfterTwoStepsController:
        def __init__(self, _rt: Any, _cfg: Any, **kwargs: Any) -> None:
            self._on_step: Any = kwargs.get("on_step")
            self.has_active_session = False
            self.supports_native_audio_stream = False
            self.action_format = "json"
            self.video_stream_fps = 0.0

        def set_ax_tree_enabled(self, _enabled: bool) -> None:
            return None

        def cancel(self) -> None:
            return None

        async def run_goal(self, _goal: str, *, gateway_url: str) -> Any:
            _ = gateway_url
            for step_num in (1, 2):
                self._on_step(
                    step_num,
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    ExecutionReceipt(action_id=f"a-{step_num}", ok=True, detail="ok"),
                )
            two_steps_done.set()
            await never_finish.wait()

    with patch("mysky.ui_server.MySkyController", _CancelAfterTwoStepsController):
        assert await hub.start_goal("Cancel after 2 steps") is True
        await asyncio.wait_for(two_steps_done.wait(), timeout=2.0)
        cancel_run_id = hub._run_id
        assert await hub.stop_goal("user_cancel") is True

    cancel_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == cancel_run_id
    ]
    assert len(cancel_traces) == 1
    assert cancel_traces[0]["completed"] is False
    assert cancel_traces[0]["steps"] == 2
    assert cancel_traces[0]["reason"] == "cancelled"

    rec_files_a = sorted((state_dir / "sessions").glob(f"run-*-{cancel_run_id}.jsonl"))
    assert len(rec_files_a) == 1
    rec_rows_a = [json.loads(ln) for ln in rec_files_a[0].read_text("utf-8").splitlines()]
    rec_ends_a = [r for r in rec_rows_a if r.get("event") == "run.end"]
    assert len(rec_ends_a) == 1
    assert rec_ends_a[0]["completed"] is False
    assert rec_ends_a[0]["steps"] == 2
    assert rec_ends_a[0]["reason_code"] == "cancelled"

    # Case B: Run directly task-cancelled (without _invalidate_active_sync) after 2 steps.
    two_steps_done.clear()
    with patch("mysky.ui_server.MySkyController", _CancelAfterTwoStepsController):
        assert await hub.start_goal("Direct task cancel after 2 steps") is True
        await asyncio.wait_for(two_steps_done.wait(), timeout=2.0)
        direct_run_id = hub._run_id
        task_b = hub._task
        assert task_b is not None
        task_b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_b

    direct_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == direct_run_id
    ]
    assert len(direct_traces) == 1
    assert direct_traces[0]["steps"] == 2
    assert direct_traces[0]["reason"] == "cancelled"

    rec_files_b = sorted((state_dir / "sessions").glob(f"run-*-{direct_run_id}.jsonl"))
    assert len(rec_files_b) == 1
    rec_rows_b = [json.loads(ln) for ln in rec_files_b[0].read_text("utf-8").splitlines()]
    rec_ends_b = [r for r in rec_rows_b if r.get("event") == "run.end"]
    assert len(rec_ends_b) == 1
    assert rec_ends_b[0]["steps"] == 2

    # Case C: Unexpected Exception after 3 executed steps.
    class _CrashAfterThreeStepsController(_CancelAfterTwoStepsController):
        async def run_goal(self, _goal: str, *, gateway_url: str) -> Any:
            _ = gateway_url
            for step_num in (1, 2, 3):
                self._on_step(
                    step_num,
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    ExecutionReceipt(action_id=f"c-{step_num}", ok=True, detail="ok"),
                )
            raise RuntimeError("gateway dropped mid-run")

    with patch("mysky.ui_server.MySkyController", _CrashAfterThreeStepsController):
        assert await hub.start_goal("Crash after 3 steps") is True
        crash_run_id = hub._run_id
        task_c = hub._task
        assert task_c is not None
        await asyncio.wait_for(task_c, timeout=2.0)

    crash_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == crash_run_id
    ]
    assert len(crash_traces) == 1
    assert crash_traces[0]["completed"] is False
    assert crash_traces[0]["steps"] == 3
    assert crash_traces[0]["reason"] == "error:RuntimeError"

    rec_files_c = sorted((state_dir / "sessions").glob(f"run-*-{crash_run_id}.jsonl"))
    assert len(rec_files_c) == 1
    rec_rows_c = [json.loads(ln) for ln in rec_files_c[0].read_text("utf-8").splitlines()]
    rec_ends_c = [r for r in rec_rows_c if r.get("event") == "run.end"]
    assert len(rec_ends_c) == 1
    assert rec_ends_c[0]["completed"] is False
    assert rec_ends_c[0]["steps"] == 3
    assert rec_ends_c[0]["reason_code"] == "error:RuntimeError"

    await hub.close()


@pytest.mark.asyncio
async def test_relay_audio_handover_partial_state_merge_and_mid_utterance_preservation(
    tmp_path: pathlib.Path,
) -> None:
    """P1 B + P2 D + P2 E: handover retires native IDs, states merge, mid-speech survives."""
    from mysky.audio import AudioGatePipeline
    from mysky.ui_server import (
        _apply_local_audio_control,
        _relay_audio_streams,
        _UiAppContext,
        _WsTicketStore,
    )

    moderate_pcm = (np.sin(2 * np.pi * 600 * np.arange(6000) / 16000) * 680).astype("<i2").tobytes()
    part_pcm = (np.sin(2 * np.pi * 465 * np.arange(2048) / 16000) * 7800).astype("<i2").tobytes()

    class _ScriptedClientWs:
        def __init__(self, script: list[Any]) -> None:
            self._script = list(script)
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any]:
            while self._script:
                nxt = self._script.pop(0)
                if callable(nxt):
                    nxt()
                    continue
                return nxt
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    class _CaptureUpstream:
        def __init__(self) -> None:
            self.sent: list[bytes | str] = []
            self._done = asyncio.Event()

        async def send(self, payload: bytes | str) -> None:
            self.sent.append(payload)

        def __aiter__(self) -> _CaptureUpstream:
            return self

        async def __anext__(self) -> str:
            await self._done.wait()
            raise StopAsyncIteration

    def _make_ctx(name: str) -> _UiAppContext:
        app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / name)
        return _UiAppContext(
            store=app.state.mysky_ui_store,
            hub=app.state.mysky_ui_hub,
            tickets=_WsTicketStore(),
            ui_token="tok-rev2",
            instance_id=f"inst-{name}",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )

    state_on = {"type": "state", "active": True, "tts_active": True, "partial_interval_ms": 450}
    state_live = {"type": "state", "active": True, "tts_active": False, "partial_interval_ms": 250}
    state_inc = {"type": "state", "active": True}

    # 1. P2 D (enterPartial): partial state preserves tts_active=True & partial_interval_ms=450.
    ctx_ep = _make_ctx("enter_partial")
    flag_ep = [False]
    ws_ep = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_on)},
            {"type": "websocket.receive", "text": json.dumps(state_inc)},
            lambda: flag_ep.__setitem__(0, True),
            {"type": "websocket.receive", "bytes": moderate_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_ep = _CaptureUpstream()
    with (
        patch.object(ctx_ep.hub, "native_audio_active", side_effect=lambda: flag_ep[0]),
        patch.object(ctx_ep.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws_ep,  # type: ignore[arg-type]
            up_ep,
            ctx=ctx_ep,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-ep-",
        )
    assert not any(ev.get("type") in {"speech_start", "barge_in"} for ev in ws_ep.sent)

    # 2. P1 B + P2 D (exitPartial): leaving native emits audio.handover & merged full state.
    ctx_xp = _make_ctx("exit_partial")
    flag_xp = [False]
    ws_xp = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_on)},
            lambda: flag_xp.__setitem__(0, True),
            {"type": "websocket.receive", "text": json.dumps(state_live)},
            {"type": "websocket.receive", "bytes": moderate_pcm},
            lambda: flag_xp.__setitem__(0, False),
            {"type": "websocket.receive", "text": json.dumps(state_inc)},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_xp = _CaptureUpstream()
    with (
        patch.object(ctx_xp.hub, "native_audio_active", side_effect=lambda: flag_xp[0]),
        patch.object(ctx_xp.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws_xp,  # type: ignore[arg-type]
            up_xp,
            ctx=ctx_xp,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-xp-",
        )
    handovers_xp = [ev for ev in ws_xp.sent if ev.get("type") == "audio.handover"]
    assert handovers_xp == [{"type": "audio.handover", "utterance_ids": ["native-xp-1"]}]
    merged_states_xp = [
        idx
        for idx, item in enumerate(up_xp.sent)
        if isinstance(item, str) and json.loads(item) == state_live
    ]
    pcm_xp = [idx for idx, item in enumerate(up_xp.sent) if isinstance(item, bytes)]
    assert len(merged_states_xp) == 1
    assert len(pcm_xp) == 1 and merged_states_xp[0] < pcm_xp[0]
    replay_gate_xp = AudioGatePipeline(settings=ctx_xp.hub.audio_settings)
    replay_ev_xp: list[Any] = []
    for item in up_xp.sent:
        if isinstance(item, str):
            replay_ev_xp.extend(_apply_local_audio_control(replay_gate_xp, json.loads(item)))
        else:
            replay_ev_xp.extend(replay_gate_xp.push_pcm16(item))
    ends_xp = [ev for ev in replay_ev_xp if ev.kind == "utterance_end" and ev.pcm16]
    assert len(ends_xp) == 1 and len(ends_xp[0].pcm16) == len(moderate_pcm)

    # 3. P1 B (unsubmitted native fallback): audio.handover retires native ID before PCM upload.
    ctx_fb = _make_ctx("fallback_handover")
    timeline_fb: list[str] = []

    class _OrderClientWs(_ScriptedClientWs):
        async def send_json(self, payload: dict[str, Any]) -> None:
            timeline_fb.append(f"hud:{payload.get('type')}")
            await super().send_json(payload)

    class _OrderUpstream(_CaptureUpstream):
        async def send(self, payload: bytes | str) -> None:
            timeline_fb.append("up:pcm" if isinstance(payload, bytes) else "up:ctrl")
            await super().send(payload)

    ws_fb = _OrderClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_live)},
            {"type": "websocket.receive", "bytes": part_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_fb = _OrderUpstream()
    with (
        patch.object(ctx_fb.hub, "native_audio_active", return_value=True),
        patch.object(ctx_fb.hub, "barge_in", return_value=True),
        patch.object(ctx_fb.hub, "submit_native_audio", return_value=False),
    ):
        await _relay_audio_streams(
            ws_fb,  # type: ignore[arg-type]
            up_fb,
            ctx=ctx_fb,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-fb-",
        )
    handovers_fb = [ev for ev in ws_fb.sent if ev.get("type") == "audio.handover"]
    assert handovers_fb == [{"type": "audio.handover", "utterance_ids": ["native-fb-1"]}]
    assert timeline_fb.index("hud:audio.handover") < timeline_fb.index("up:pcm")

    # 4. P2 E (split): entering native mid-speech defers until upstream utterance ends.
    ctx_sp = _make_ctx("split_mid_speech")
    flag_sp = [False]
    ws_sp = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_live)},
            {"type": "websocket.receive", "bytes": part_pcm},
            {"type": "websocket.receive", "bytes": part_pcm},
            lambda: flag_sp.__setitem__(0, True),
            {"type": "websocket.receive", "bytes": part_pcm},
            {"type": "websocket.receive", "bytes": part_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_sp = _CaptureUpstream()
    with (
        patch.object(ctx_sp.hub, "native_audio_active", side_effect=lambda: flag_sp[0]),
        patch.object(ctx_sp.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws_sp,  # type: ignore[arg-type]
            up_sp,
            ctx=ctx_sp,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-sp-",
        )
    up_pcm_sp = [len(item) for item in up_sp.sent if isinstance(item, bytes)]
    up_ctrls_sp = [json.loads(item)["type"] for item in up_sp.sent if isinstance(item, str)]
    assert up_pcm_sp == [4096, 4096, 4096, 4096]
    assert "reset" not in up_ctrls_sp
    assert up_ctrls_sp == ["state", "flush"]

    # 5. P2 E (onset): leaving native with pre-onset buffered PCM forwards it ahead of tail.
    ctx_on = _make_ctx("onset_handover")
    flag_on = [True]
    ws_on = _ScriptedClientWs(
        [
            {"type": "websocket.receive", "text": json.dumps(state_live)},
            {"type": "websocket.receive", "bytes": part_pcm[:1024]},
            lambda: flag_on.__setitem__(0, False),
            {"type": "websocket.receive", "bytes": part_pcm[1024:]},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_on = _CaptureUpstream()
    with (
        patch.object(ctx_on.hub, "native_audio_active", side_effect=lambda: flag_on[0]),
        patch.object(ctx_on.hub, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            ws_on,  # type: ignore[arg-type]
            up_on,
            ctx=ctx_on,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-on-",
        )
    up_pcm_on = [len(item) for item in up_on.sent if isinstance(item, bytes)]
    assert up_pcm_on == [1024, 3072]
    replay_gate_on = AudioGatePipeline(settings=ctx_on.hub.audio_settings)
    replay_ev_on: list[Any] = []
    for item in up_on.sent:
        if isinstance(item, str):
            replay_ev_on.extend(_apply_local_audio_control(replay_gate_on, json.loads(item)))
        else:
            replay_ev_on.extend(replay_gate_on.push_pcm16(item))
    ends_on = [ev for ev in replay_ev_on if ev.kind == "utterance_end" and ev.pcm16]
    assert len(ends_on) == 1 and len(ends_on[0].pcm16) == len(part_pcm)


@pytest.mark.asyncio
async def test_stale_mid_task_utterance_suppressed_after_stop_on_local_and_gateway_paths(
    tmp_path: pathlib.Path,
) -> None:
    """P1 C: external stop invalidates mid-task ASR finals while post-stop speech works."""
    from mysky.audio import ASRBackend
    from mysky.ui_server import (
        _relay_audio_streams,
        _run_local_asr_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()

    # Part 1: Local SenseVoice path (_run_local_asr_loop).
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_idx = [0]

    class _DelayedLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            _ = (pcm16, sample_rate)
            call_idx[0] += 1
            if call_idx[0] == 1:
                first_started.set()
                await release_first.wait()
                return "旧任务指令"
            return "新任务指令"

    app_loc = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "stale_local",
        local_asr=_DelayedLocalASR(),
    )
    hub_loc = app_loc.state.mysky_ui_hub
    hub_loc._run_id = 1
    hub_loc._state = "running"
    ctx_loc = _UiAppContext(
        store=app_loc.state.mysky_ui_store,
        hub=hub_loc,
        tickets=_WsTicketStore(),
        ui_token="tok-stale-loc",
        instance_id="inst-stale-loc",
        virtual_runtime=True,
        dist_dir=tmp_path / "dist",
    )
    in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    sent_loc: list[dict[str, Any]] = []
    final_count_ev = asyncio.Event()

    class _QueueWs:
        async def receive(self) -> dict[str, Any]:
            return await in_q.get()

        async def send_json(self, payload: dict[str, Any]) -> None:
            sent_loc.append(payload)
            if payload.get("type") == "transcript.final":
                final_count_ev.set()

    loop_task = asyncio.create_task(
        _run_local_asr_loop(_QueueWs(), asyncio.Lock(), ctx_loc)  # type: ignore[arg-type]
    )
    await in_q.put(
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})}
    )
    await in_q.put({"type": "websocket.receive", "bytes": pcm_300ms})
    await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    # External POST /api/stop stops run 1 before delayed ASR finishes.
    assert await hub_loc.stop_goal("emergency_stop") is True
    assert hub_loc.active_run_id() is None
    release_first.set()
    await asyncio.wait_for(final_count_ev.wait(), timeout=2.0)

    # Subsequent utterance spoken AFTER stop succeeds cleanly.
    final_count_ev.clear()
    await in_q.put(
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})}
    )
    await in_q.put({"type": "websocket.receive", "bytes": pcm_300ms})
    await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
    await asyncio.wait_for(final_count_ev.wait(), timeout=2.0)
    await in_q.put({"type": "websocket.disconnect"})
    await asyncio.wait_for(loop_task, timeout=2.0)

    finals_loc = [m for m in sent_loc if m.get("type") == "transcript.final"]
    assert len(finals_loc) == 2
    assert finals_loc[0]["origin_run_id"] == 1
    assert finals_loc[0]["stale_after_stop"] is True
    assert finals_loc[0]["suppressed"] is True
    assert finals_loc[0]["text"] == ""
    assert finals_loc[1]["text"] == "新任务指令"
    assert finals_loc[1].get("stale_after_stop") is None

    # Part 2: Gateway relay path (_relay_audio_streams) + stopped native exit drops pre-stop PCM.
    app_gw = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "stale_gw")
    hub_gw = app_gw.state.mysky_ui_hub
    hub_gw._run_id = 1
    hub_gw._state = "running"
    ctx_gw = _UiAppContext(
        store=app_gw.state.mysky_ui_store,
        hub=hub_gw,
        tickets=_WsTicketStore(),
        ui_token="tok-stale-gw",
        instance_id="inst-stale-gw",
        virtual_runtime=True,
        dist_dir=tmp_path / "dist",
    )
    up_out_q: asyncio.Queue[str | None] = asyncio.Queue()
    gw_in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    sent_gw: list[dict[str, Any]] = []
    gw_ev = asyncio.Event()

    class _RelayClientWs:
        async def receive(self) -> dict[str, Any]:
            return await gw_in_q.get()

        async def send_json(self, payload: dict[str, Any]) -> None:
            sent_gw.append(payload)
            gw_ev.set()

    class _RelayUpstream:
        def __init__(self) -> None:
            self.sent: list[bytes | str] = []

        async def send(self, payload: bytes | str) -> None:
            self.sent.append(payload)

        def __aiter__(self) -> _RelayUpstream:
            return self

        async def __anext__(self) -> str:
            nxt = await up_out_q.get()
            if nxt is None:
                raise StopAsyncIteration
            return nxt

    up_gw = _RelayUpstream()
    relay_task = asyncio.create_task(
        _relay_audio_streams(
            _RelayClientWs(),  # type: ignore[arg-type]
            up_gw,
            ctx=ctx_gw,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-stop-",
        )
    )
    await up_out_q.put(json.dumps({"type": "barge_in", "utterance_id": 1}))
    await asyncio.wait_for(gw_ev.wait(), timeout=2.0)
    gw_ev.clear()

    assert await hub_gw.stop_goal("emergency_stop") is True
    await up_out_q.put(
        json.dumps({"type": "transcript.final", "utterance_id": 1, "text": "停止前旧语音"})
    )
    await asyncio.wait_for(gw_ev.wait(), timeout=2.0)
    gw_ev.clear()

    await up_out_q.put(json.dumps({"type": "speech_start", "utterance_id": 2}))
    await asyncio.wait_for(gw_ev.wait(), timeout=2.0)
    gw_ev.clear()
    await up_out_q.put(
        json.dumps({"type": "transcript.final", "utterance_id": 2, "text": "停止后新语音"})
    )
    await asyncio.wait_for(gw_ev.wait(), timeout=2.0)
    await gw_in_q.put({"type": "websocket.disconnect"})
    await up_out_q.put(None)
    await asyncio.wait_for(relay_task, timeout=2.0)

    finals_gw = [m for m in sent_gw if m.get("type") == "transcript.final"]
    assert len(finals_gw) == 2
    assert finals_gw[0]["origin_run_id"] == 1
    assert finals_gw[0]["stale_after_stop"] is True
    assert finals_gw[0]["suppressed"] is True
    assert finals_gw[0]["text"] == ""
    assert finals_gw[1]["text"] == "停止后新语音"
    assert finals_gw[1].get("stale_after_stop") is None

    # Part 3: Stopped native run emits audio.handover and does NOT forward pre-stop native PCM.
    app_nat = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "stale_nat")
    hub_nat = app_nat.state.mysky_ui_hub
    hub_nat._run_id = 1
    hub_nat._state = "running"
    ctx_nat = _UiAppContext(
        store=app_nat.state.mysky_ui_store,
        hub=hub_nat,
        tickets=_WsTicketStore(),
        ui_token="tok-stale-nat",
        instance_id="inst-stale-nat",
        virtual_runtime=True,
        dist_dir=tmp_path / "dist",
    )
    nat_flag = [True]
    nat_sent: list[dict[str, Any]] = []
    nat_up = _RelayUpstream()
    nat_script: list[Any] = [
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})},
        {"type": "websocket.receive", "bytes": pcm_300ms},
        lambda: (
            nat_flag.__setitem__(0, False),
            setattr(hub_nat, "_state", "idle"),
            setattr(hub_nat, "_run_id", 2),
        ),
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})},
    ]

    class _NatScriptWs:
        async def receive(self) -> dict[str, Any]:
            while nat_script:
                nxt = nat_script.pop(0)
                if callable(nxt):
                    nxt()
                    continue
                return nxt
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            nat_sent.append(payload)

    with (
        patch.object(hub_nat, "native_audio_active", side_effect=lambda: nat_flag[0]),
        patch.object(hub_nat, "barge_in", return_value=True),
    ):
        await _relay_audio_streams(
            _NatScriptWs(),  # type: ignore[arg-type]
            nat_up,
            ctx=ctx_nat,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-stop-",
        )
    assert any(
        ev == {"type": "audio.handover", "utterance_ids": ["native-stop-1"]} for ev in nat_sent
    )
    assert not any(isinstance(item, bytes) for item in nat_up.sent)


@pytest.mark.asyncio
async def test_ui_hub_same_tick_cancel_emits_unique_run_end_and_records_inflight_dispatch_step(
    tmp_path: pathlib.Path,
) -> None:
    """P2 F + P2 G: same-tick cancels emit unique run.end; in-flight dispatch steps are counted."""
    import threading
    import time

    # Part 1 (P2 F): Same-tick instant stop, immediate replacement, and direct cancel
    # all emit unique run.end in both Trace and JSONL (and Trace-only when record_session=False).
    state_dir = tmp_path / "p2f_state"
    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner([]))
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]

    try:
        cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        app = create_ui_app(cfg, virtual_runtime=True, state_dir=state_dir)
        store = app.state.mysky_ui_store
        hub = app.state.mysky_ui_hub

        # P2 F without session recording (recorder is None): Trace MUST still emit unique run.end.
        assert await hub.start_goal("instant no recorder") is True
        rid_norec = hub._run_id
        assert await hub.stop_goal("instant") is True
        ends_norec = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_norec
        ]
        assert len(ends_norec) == 1
        assert ends_norec[0]["steps"] == 0
        assert ends_norec[0]["reason"] == "cancelled"

        # Enable session recording for instant / immediateNew / early checks.
        store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))

        assert await hub.start_goal("instant with recorder") is True
        rid_inst = hub._run_id
        assert await hub.stop_goal("instant") is True

        assert await hub.start_goal("replaced immediately") is True
        rid_repl = hub._run_id
        assert await hub.start_goal("replacement goal") is True
        rid_new = hub._run_id
        new_task = hub._task
        assert new_task is not None
        await asyncio.wait_for(new_task, timeout=3.0)

        assert await hub.start_goal("early direct cancel") is True
        rid_early = hub._run_id
        early_task = hub._task
        assert early_task is not None
        early_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await early_task
        await asyncio.sleep(0.02)

        for rid in (rid_inst, rid_repl, rid_early):
            t_ends = [
                ev
                for ev in hub.traces_list()
                if ev.get("kind") == "run.end" and ev.get("run_id") == rid
            ]
            assert len(t_ends) == 1, f"missing/duplicate trace run.end for run {rid}: {t_ends}"
            assert t_ends[0]["steps"] == 0
            assert t_ends[0]["reason"] == "cancelled"
            j_files = sorted((state_dir / "sessions").glob(f"run-*-{rid}.jsonl"))
            assert len(j_files) == 1
            j_rows = [json.loads(ln) for ln in j_files[0].read_text("utf-8").splitlines()]
            j_ends = [r for r in j_rows if r.get("event") == "run.end"]
            assert len(j_ends) == 1
            assert j_ends[0]["steps"] == 0

        new_ends = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_new
        ]
        assert len(new_ends) == 1
        assert new_ends[0]["completed"] is True
        await hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task

    # Part 2 (P2 G): stop_goal() during post-dispatch return window still counts executed click #2.
    dispatched_kinds: list[str] = []
    second_dispatch_entered = threading.Event()

    class _SlowReturnRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            receipt = super().dispatch(action, action_id)
            dispatched_kinds.append(action.kind.value)
            if len(dispatched_kinds) == 2:
                second_dispatch_entered.set()
                time.sleep(0.08)
            return receipt

    class _TwoClickPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt = _SlowReturnRuntime()
    gw_app2 = create_gateway_app(AppSettings(), planner=_TwoClickPlanner())
    gw_srv2 = uvicorn.Server(uvicorn.Config(gw_app2, host="127.0.0.1", port=0, log_level="error"))
    gw_task2 = asyncio.create_task(gw_srv2.serve())
    while not gw_srv2.started:
        await asyncio.sleep(0.01)
    gw_port2 = gw_srv2.servers[0].sockets[0].getsockname()[1]

    try:
        state_dir2 = tmp_path / "p2g_state"
        cfg2 = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port2}/ws/session")
        app2 = create_ui_app(
            cfg2,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=state_dir2,
        )
        store2 = app2.state.mysky_ui_store
        store2.update(UiSettingsPatch(expected_revision=store2.get().revision, record_session=True))
        hub2 = app2.state.mysky_ui_hub

        assert await hub2.start_goal("two clicks then stop during dispatch return") is True
        rid_disp = hub2._run_id
        assert await asyncio.to_thread(second_dispatch_entered.wait, 4.0) is True
        assert await hub2.stop_goal("stop_during_dispatch") is True

        assert len(dispatched_kinds) == 2
        assert sum(b.clicked_count for b in rt.buttons) == 2

        disp_traces = [
            ev
            for ev in hub2.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_disp
        ]
        assert len(disp_traces) == 1
        assert disp_traces[0]["steps"] == 2
        assert disp_traces[0]["reason"] == "cancelled"

        disp_files = sorted((state_dir2 / "sessions").glob(f"run-*-{rid_disp}.jsonl"))
        assert len(disp_files) == 1
        disp_rows = [json.loads(ln) for ln in disp_files[0].read_text("utf-8").splitlines()]
        disp_steps = [r["step"] for r in disp_rows if r.get("event") == "step"]
        disp_ends = [r for r in disp_rows if r.get("event") == "run.end"]
        assert disp_steps == [1, 2]
        assert len(disp_ends) == 1
        assert disp_ends[0]["steps"] == 2
        assert disp_ends[0]["reason_code"] == "cancelled"
        await hub2.close()
    finally:
        gw_srv2.should_exit = True
        await gw_task2


@pytest.mark.asyncio
async def test_rev3_native_audio_handover_stale_reconnect_subframe_and_slow_dispatch_reconciliation(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 regression: P1 B (submitted native ID handover), P1 C (native loop stale reconnect),
    P2 E (sub-frame <1024B carry on native entry), and P2 G (>1s slow dispatch receipt)."""
    import contextlib
    import threading
    import time

    from mysky.ui_server import (
        _relay_audio_streams,
        _run_native_audio_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    tone_4096 = (np.sin(2 * np.pi * 465 * np.arange(2048) / 16000) * 7800).astype("<i2").tobytes()
    assert len(tone_4096) == 4096
    silence_1s = b"\x00" * 32768

    def _make_ctx(name: str) -> _UiAppContext:
        app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / name)
        return _UiAppContext(
            store=app.state.mysky_ui_store,
            hub=app.state.mysky_ui_hub,
            tickets=_WsTicketStore(),
            ui_token=f"tok-{name}",
            instance_id=f"inst-{name}",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )

    class _ScriptWs:
        def __init__(self, steps: list[Any]) -> None:
            self._steps = list(steps)
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any]:
            while self._steps:
                nxt = self._steps.pop(0)
                if callable(nxt):
                    nxt()
                    continue
                return nxt
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    class _CapUpstream:
        def __init__(self) -> None:
            self.sent: list[bytes | str] = []
            self._done = asyncio.Event()

        async def send(self, payload: bytes | str) -> None:
            self.sent.append(payload)

        def __aiter__(self) -> _CapUpstream:
            return self

        async def __anext__(self) -> str:
            await self._done.wait()
            raise StopAsyncIteration

        async def __aenter__(self) -> _CapUpstream:
            return self

        async def __aexit__(self, *args: Any) -> None:
            self._done.set()

    # 1. P1 B: Submitted native utterance stopped before transcript.final MUST be retired on exit.
    ctx_b = _make_ctx("rev3_p1b")
    ctx_b.hub._run_id = 1
    ctx_b.hub._state = "running"
    native_b = [True]
    submitted_ids_b: list[str] = []

    async def _accept_native(
        pcm: bytes, *, sample_rate: int, utterance_id: str, auto_steer: bool
    ) -> bool:
        _ = (pcm, sample_rate, auto_steer)
        submitted_ids_b.append(utterance_id)
        return True

    ws_b = _ScriptWs(
        [
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})},
            {"type": "websocket.receive", "bytes": tone_4096},
            {"type": "websocket.receive", "bytes": silence_1s},
            lambda: (
                native_b.__setitem__(0, False),
                setattr(ctx_b.hub, "_state", "idle"),
                setattr(ctx_b.hub, "_run_id", 2),
            ),
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})},
        ]
    )
    up_b = _CapUpstream()
    with (
        patch.object(ctx_b.hub, "native_audio_active", side_effect=lambda: native_b[0]),
        patch.object(ctx_b.hub, "barge_in", return_value=True),
        patch.object(ctx_b.hub, "submit_native_audio", side_effect=_accept_native),
    ):
        await _relay_audio_streams(
            ws_b,  # type: ignore[arg-type]
            up_b,
            ctx=ctx_b,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-sub-",
        )
    assert submitted_ids_b == ["native-sub-1"]
    assert any(
        ev == {"type": "audio.handover", "utterance_ids": ["native-sub-1"]} for ev in ws_b.sent
    ), f"missing handover for submitted native uid: {ws_b.sent}"

    # 2. P1 C: _run_native_audio_loop must NOT replay pre-stop PCM on flush or silence after stop,
    #    yet MUST reconnect and forward a genuine new utterance started while idle.
    ctx_c = _make_ctx("rev3_p1c")
    ctx_c.hub._run_id = 1
    ctx_c.hub._state = "running"
    reconnect_calls = [0]
    up_c = _CapUpstream()

    def _fake_upstream_conn(_cfg: Any) -> _CapUpstream:
        reconnect_calls[0] += 1
        return up_c

    ws_c = _ScriptWs(
        [
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})},
            {"type": "websocket.receive", "bytes": tone_4096},
            lambda: (
                setattr(ctx_c.hub, "_state", "idle"),
                setattr(ctx_c.hub, "_run_id", 2),
            ),
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush", "ack": True})},
        ]
    )
    with (
        patch.object(ctx_c.hub, "barge_in", return_value=True),
        patch.object(ctx_c.hub, "submit_native_audio", return_value=False),
        patch("mysky.ui_server._build_upstream_audio_conn", side_effect=_fake_upstream_conn),
    ):
        await _run_native_audio_loop(
            ws_c,  # type: ignore[arg-type]
            asyncio.Lock(),
            ctx_c,
            native_utt_prefix="native-retry-",
        )
    assert reconnect_calls[0] == 0
    assert up_c.sent == []
    assert any(
        ev == {"type": "audio.handover", "utterance_ids": ["native-retry-1"]} for ev in ws_c.sent
    )
    assert any(ev == {"type": "audio.flushed"} for ev in ws_c.sent)

    # Genuine new idle utterance after stop STILL reconnects and forwards to upstream cleanly.
    ctx_c2 = _make_ctx("rev3_p1c_idle")
    ctx_c2.hub._run_id = 1
    ctx_c2.hub._state = "running"
    reconnect_calls2 = [0]
    up_c2 = _CapUpstream()

    def _fake_upstream_conn2(_cfg: Any) -> _CapUpstream:
        reconnect_calls2[0] += 1
        return up_c2

    ws_c2 = _ScriptWs(
        [
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})},
            {"type": "websocket.receive", "bytes": tone_4096},
            lambda: (
                setattr(ctx_c2.hub, "_state", "idle"),
                setattr(ctx_c2.hub, "_run_id", 2),
            ),
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})},
            {"type": "websocket.receive", "bytes": tone_4096},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    with (
        patch.object(ctx_c2.hub, "barge_in", return_value=True),
        patch.object(ctx_c2.hub, "submit_native_audio", return_value=False),
        patch("mysky.ui_server._build_upstream_audio_conn", side_effect=_fake_upstream_conn2),
    ):
        await _run_native_audio_loop(
            ws_c2,  # type: ignore[arg-type]
            asyncio.Lock(),
            ctx_c2,
            native_utt_prefix="native-retry2-",
        )
    assert reconnect_calls2[0] == 1
    assert any(isinstance(item, bytes) and len(item) == 4096 for item in up_c2.sent)

    # 3. P2 E: Sub-frame (<1024B) PCM buffered in upstream_gate before native entry is carried into local_gate.
    ctx_e = _make_ctx("rev3_p2e")
    ctx_e.hub._run_id = 1
    ctx_e.hub._state = "running"
    native_e = [False]
    native_pcms_e: list[bytes] = []

    async def _capture_native(
        pcm: bytes, *, sample_rate: int, utterance_id: str, auto_steer: bool
    ) -> bool:
        _ = (sample_rate, utterance_id, auto_steer)
        native_pcms_e.append(pcm)
        return True

    ws_e = _ScriptWs(
        [
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})},
            {"type": "websocket.receive", "bytes": tone_4096[:768]},
            lambda: native_e.__setitem__(0, True),
            {"type": "websocket.receive", "bytes": tone_4096[768:]},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
        ]
    )
    up_e = _CapUpstream()
    with (
        patch.object(ctx_e.hub, "native_audio_active", side_effect=lambda: native_e[0]),
        patch.object(ctx_e.hub, "barge_in", return_value=True),
        patch.object(ctx_e.hub, "submit_native_audio", side_effect=_capture_native),
    ):
        await _relay_audio_streams(
            ws_e,  # type: ignore[arg-type]
            up_e,
            ctx=ctx_e,
            send_lock=asyncio.Lock(),
            native_utt_prefix="native-subframe-",
        )
    assert [len(b) for b in native_pcms_e] == [4096]

    # 4. P2 G: >1s post-dispatch return keeps stop_goal() fast (<=0.6s) AND reconciles step #2 in Trace + JSONL.
    dispatched_g: list[str] = []
    second_entered = threading.Event()

    class _VerySlowReturnRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            receipt = super().dispatch(action, action_id)
            dispatched_g.append(action.kind.value)
            if len(dispatched_g) == 2:
                second_entered.set()
                time.sleep(1.25)
            return receipt

    class _TwoClickSlowPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt_g = _VerySlowReturnRuntime()
    gw_app_g = create_gateway_app(AppSettings(), planner=_TwoClickSlowPlanner())
    gw_srv_g = uvicorn.Server(uvicorn.Config(gw_app_g, host="127.0.0.1", port=0, log_level="error"))
    gw_task_g = asyncio.create_task(gw_srv_g.serve())
    while not gw_srv_g.started:
        await asyncio.sleep(0.01)
    gw_port_g = gw_srv_g.servers[0].sockets[0].getsockname()[1]
    try:
        state_dir_g = tmp_path / "rev3_p2g_state"
        cfg_g = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port_g}/ws/session")
        app_g = create_ui_app(
            cfg_g,
            virtual_runtime=True,
            runtime_factory=lambda: rt_g,
            state_dir=state_dir_g,
        )
        store_g = app_g.state.mysky_ui_store
        store_g.update(
            UiSettingsPatch(expected_revision=store_g.get().revision, record_session=True)
        )
        hub_g = app_g.state.mysky_ui_hub

        assert await hub_g.start_goal("slow dispatch reconciliation") is True
        rid_g = hub_g._run_id
        assert await asyncio.to_thread(second_entered.wait, 4.0) is True
        t_stop = time.monotonic()
        assert await hub_g.stop_goal("stop_slow_dispatch") is True
        stop_elapsed = time.monotonic() - t_stop
        assert stop_elapsed < 0.75, f"stop_goal blocked too long: {stop_elapsed:.3f}s"
        assert hub_g._state == "idle"
        assert hub_g._task is None

        # Wait for the 1.25s slow dispatch to return and finalize the cancelled run cleanly.
        for draining in list(hub_g._draining_tasks):
            if not draining.done():
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(draining), timeout=3.0)
        assert len(dispatched_g) == 2
        assert sum(b.clicked_count for b in rt_g.buttons) == 2
        g_traces = [
            ev
            for ev in hub_g.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_g
        ]
        assert len(g_traces) == 1
        assert g_traces[0]["steps"] == 2
        g_files = sorted((state_dir_g / "sessions").glob(f"run-*-{rid_g}.jsonl"))
        assert len(g_files) == 1
        g_rows = [json.loads(ln) for ln in g_files[0].read_text("utf-8").splitlines()]
        assert [r["step"] for r in g_rows if r.get("event") == "step"] == [1, 2]
        g_ends = [r for r in g_rows if r.get("event") == "run.end"]
        assert len(g_ends) == 1
        assert g_ends[0]["steps"] == 2
        await hub_g.close()
    finally:
        gw_srv_g.should_exit = True
        await gw_task_g


@pytest.mark.asyncio
async def test_rev4_triple_replace_shield_native_flush_defer_and_issue30_proxy_suppression(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 4: triple-replace shield, lock-ordered native audio.flushed, and Issue #30 proxy guard."""
    import math
    import struct
    import threading
    import time

    from mysky.ui_server import (
        _relay_audio_streams,
        _run_native_audio_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    def _make_ctx(name: str) -> _UiAppContext:
        app_ctx = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / name)
        return _UiAppContext(
            store=app_ctx.state.mysky_ui_store,
            hub=app_ctx.state.mysky_ui_hub,
            tickets=_WsTicketStore(),
            ui_token=f"tok-{name}",
            instance_id=f"inst-{name}",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )

    def _tone_pcm16(n_bytes: int, amp: int = 8000, freq_hz: float = 440.0) -> bytes:
        n_samples = n_bytes // 2
        return b"".join(
            struct.pack("<h", int(amp * math.sin(2.0 * math.pi * freq_hz * i / 16000.0)))
            for i in range(n_samples)
        )

    # 1. Triple rapid replacement: R1 (1.25s slow click #2) -> R2 -> R3 must NOT drop R1 step #2
    #    and must NOT overlap R3's physical click with R1's in-flight click.
    dispatch_lock = threading.Lock()
    in_flight = 0
    max_concurrent = 0
    dispatch_count = 0
    r1_second_entered = threading.Event()
    r1_second_finished_at = 0.0
    r3_first_started_at = 0.0

    class _OverlapProbeRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: Any, action_id: str) -> Any:
            nonlocal in_flight, max_concurrent, dispatch_count
            nonlocal r1_second_finished_at, r3_first_started_at
            with dispatch_lock:
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
                dispatch_count += 1
                idx = dispatch_count
                if idx == 3:
                    r3_first_started_at = time.monotonic()
            try:
                receipt = super().dispatch(action, action_id)
                if idx == 2:
                    r1_second_entered.set()
                    time.sleep(1.25)
                    r1_second_finished_at = time.monotonic()
                return receipt
            finally:
                with dispatch_lock:
                    in_flight -= 1

    class _SlowThenDonePlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.goal == "run1 slow" and ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt = _OverlapProbeRuntime()
    gw_app = create_gateway_app(AppSettings(), planner=_SlowThenDonePlanner())
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
    try:
        state_dir = tmp_path / "rev4_triple_state"
        cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=state_dir,
        )
        store = app.state.mysky_ui_store
        store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))
        hub = app.state.mysky_ui_hub

        assert await hub.start_goal("run1 slow") is True
        rid1 = hub._run_id
        assert await asyncio.to_thread(r1_second_entered.wait, 4.0) is True
        # Replace R1 with R2, then immediately replace R2 with R3 while R1 is still draining.
        assert await hub.start_goal("run2 cancelled fast") is True
        rid2 = hub._run_id
        assert await hub.start_goal("run3 successor") is True
        rid3 = hub._run_id

        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end:
            r3_ends = [
                ev
                for ev in hub.traces_list()
                if ev.get("kind") == "run.end" and ev.get("run_id") == rid3
            ]
            if r3_ends and not hub._draining_tasks:
                break
            await asyncio.sleep(0.03)

        assert max_concurrent == 1, f"OS clicks overlapped across runs: {max_concurrent}"
        assert r1_second_finished_at > 0.0
        assert r3_first_started_at >= r1_second_finished_at - 0.005
        r1_traces = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid1
        ]
        assert len(r1_traces) == 1 and r1_traces[0]["steps"] == 2
        r1_files = sorted((state_dir / "sessions").glob(f"run-*-{rid1}.jsonl"))
        assert len(r1_files) == 1
        r1_rows = [json.loads(ln) for ln in r1_files[0].read_text("utf-8").splitlines()]
        assert [r["step"] for r in r1_rows if r.get("event") == "step"] == [1, 2]
        assert [r["steps"] for r in r1_rows if r.get("event") == "run.end"] == [2]
        r2_traces = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid2
        ]
        assert len(r2_traces) == 1 and r2_traces[0]["steps"] == 0
        await hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task

    # 2. _run_native_audio_loop must NOT emit premature audio.flushed while a submitted native UID
    #    is unsettled — both when flush(ack=True) triggers submit AND when submit already happened.
    class _QueueWs:
        def __init__(self) -> None:
            self.q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            self.sent: list[dict[str, Any]] = []

        async def receive(self) -> dict[str, Any]:
            return await self.q.get()

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    tone_8192 = _tone_pcm16(8192)
    silence_32768 = b"\x00" * 32768

    for case_name in ("flush_triggers_submit", "already_submitted_before_flush"):
        ctx_n = _make_ctx(f"rev4_nat_{case_name}")
        ws_n = _QueueWs()
        lock_n = asyncio.Lock()
        ctx_n.hub.register_audio_client(ws_n, lock_n)
        submitted_uids: list[str] = []

        async def _submit_ok(
            pcm: bytes,
            *,
            sample_rate: int = 16000,
            utterance_id: str = "",
            auto_steer: bool | None = None,
            sink: list[str] = submitted_uids,
        ) -> bool:
            _ = (pcm, sample_rate, auto_steer)
            sink.append(utterance_id)
            return True

        with (
            patch.object(ctx_n.hub, "active_run_id", return_value=7),
            patch.object(ctx_n.hub, "barge_in", return_value=True),
            patch.object(ctx_n.hub, "submit_native_audio", side_effect=_submit_ok),
        ):
            loop_task = asyncio.create_task(
                _run_native_audio_loop(
                    ws_n,  # type: ignore[arg-type]
                    lock_n,
                    ctx_n,
                    native_utt_prefix="native-r4-",
                )
            )
            await ws_n.q.put(
                {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})}
            )
            await ws_n.q.put({"type": "websocket.receive", "bytes": tone_8192})
            if case_name == "already_submitted_before_flush":
                await ws_n.q.put({"type": "websocket.receive", "bytes": silence_32768})
            await ws_n.q.put(
                {"type": "websocket.receive", "text": json.dumps({"type": "flush", "ack": True})}
            )
            for _ in range(50):
                if submitted_uids:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            assert len(submitted_uids) == 1
            # Strictly NO premature audio.flushed before transcript.final arrives!
            assert not any(m.get("type") == "audio.flushed" for m in ws_n.sent), case_name
            await ctx_n.hub.broadcast_audio_transcript(
                {
                    "type": "transcript.final",
                    "text": "请打开黄色文件夹",
                    "utterance_id": submitted_uids[0],
                    "native_audio": True,
                    "is_stop": False,
                    "suppressed": False,
                }
            )
            await ws_n.q.put({"type": "websocket.disconnect"})
            await loop_task
        ctx_n.hub.unregister_audio_client(ws_n)
        types = [m.get("type") for m in ws_n.sent]
        assert "transcript.final" in types and "audio.flushed" in types
        assert types.index("transcript.final") < types.index("audio.flushed")

    # 3. _relay_audio_streams native branch flush(ack=True) symmetry + Issue #30 proxy suppression.
    class _UpstreamMock:
        def __init__(self, incoming: list[str] | None = None) -> None:
            self.sent: list[Any] = []
            self._incoming = list(incoming or [])

        async def send(self, payload: Any) -> None:
            self.sent.append(payload)

        def __aiter__(self) -> _UpstreamMock:
            return self

        async def __anext__(self) -> str:
            if not self._incoming:
                await asyncio.sleep(10.0)
                raise StopAsyncIteration
            return self._incoming.pop(0)

    # 3a: Native idle flush(ack=True) + fallback flush(ack=True) forwarding in _relay_audio_streams.
    ctx_r = _make_ctx("rev4_relay")
    ws_r = _QueueWs()
    lock_r = asyncio.Lock()
    ctx_r.hub.register_audio_client(ws_r, lock_r)
    up_r = _UpstreamMock()
    with (
        patch.object(ctx_r.hub, "native_audio_active", return_value=True),
        patch.object(ctx_r.hub, "active_run_id", return_value=3),
        patch.object(ctx_r.hub, "barge_in", return_value=True),
        patch.object(ctx_r.hub, "submit_native_audio", return_value=False),
    ):
        await ws_r.q.put(
            {"type": "websocket.receive", "text": json.dumps({"type": "flush", "ack": True})}
        )
        await ws_r.q.put({"type": "websocket.receive", "bytes": tone_8192})
        await ws_r.q.put(
            {"type": "websocket.receive", "text": json.dumps({"type": "flush", "ack": True})}
        )
        await ws_r.q.put({"type": "websocket.disconnect"})
        await _relay_audio_streams(
            ws_r,  # type: ignore[arg-type]
            up_r,
            ctx=ctx_r,
            send_lock=lock_r,
            native_utt_prefix="native-sym-",
        )
    ctx_r.hub.unregister_audio_client(ws_r)
    assert any(m.get("type") == "audio.flushed" for m in ws_r.sent)
    up_ctrls = [json.loads(x) for x in up_r.sent if isinstance(x, str)]
    assert {"type": "flush", "ack": True} in up_ctrls

    # 3b: Issue #30 un-upgraded external gateway proxy guard in _upstream_to_client.
    hotword_hallucination = (
        "浏览器，Chrome，Safari，Firefox，Edge，哔哩哔哩，B站，小红书，知乎，微博，抖音，"
        "淘宝，京东，微信，飞书，钉钉，GitHub，YouTube，Google，tab，标签页，关闭，停止，停下，打开。"
    )
    ws_h = _QueueWs()
    lock_h = asyncio.Lock()
    up_h = _UpstreamMock(
        incoming=[
            json.dumps({"type": "speech_start", "utterance_id": 1}),
            json.dumps(
                {"type": "transcript.partial", "text": hotword_hallucination, "utterance_id": 1}
            ),
            json.dumps(
                {
                    "type": "transcript.final",
                    "text": hotword_hallucination,
                    "is_stop": False,
                    "suppressed": False,
                    "utterance_id": 1,
                }
            ),
        ]
    )
    with patch.object(ctx_r.hub, "native_audio_active", return_value=False):
        relay_h = asyncio.create_task(
            _relay_audio_streams(
                ws_h,  # type: ignore[arg-type]
                up_h,
                ctx=ctx_r,
                send_lock=lock_h,
                native_utt_prefix="native-h-",
            )
        )
        for _ in range(50):
            if any(m.get("type") == "transcript.final" for m in ws_h.sent):
                break
            await asyncio.sleep(0.01)
        await ws_h.q.put({"type": "websocket.disconnect"})
        await relay_h
    assert not any(m.get("type") == "transcript.partial" for m in ws_h.sent)
    finals_h = [m for m in ws_h.sent if m.get("type") == "transcript.final"]
    assert len(finals_h) == 1
    assert finals_h[0]["suppressed"] is True
    assert finals_h[0]["text"] == ""
    assert finals_h[0]["is_stop"] is False


def test_rev5_atomic_action_trace_wire_and_privacy_redaction() -> None:
    """Rev 5: Trace events carry raw atomic-action DSL (not JSON) with non-verbose redaction."""
    from mysky.client.controller import _format_proposal_atomic_action
    from mysky.protocol import ActionProposal
    from mysky.ui_server import _sanitize_trace_event

    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(540, 103))
    prop = ActionProposal(
        session_id="s1",
        revision=1,
        frame_seq=1,
        action_id="a1",
        action=click_act,
        latency_ms=280.0,
        model="AURA_2",
        raw_text="<think>plan</think><|im_start|>move 540,103\nclick<|im_end|>",
    )
    wire = prop.to_wire()
    assert wire["raw_text"] == prop.raw_text
    assert _format_proposal_atomic_action(wire, click_act) == "move 540,103\nclick"

    # Legacy gateway omitting raw_text, returning JSON, or mixing prose + JSON falls back to canonical DSL.
    assert _format_proposal_atomic_action({"model": "legacy"}, click_act) == "move 540,103\nclick"
    assert (
        _format_proposal_atomic_action({"raw_text": '{"action": "click"}'}, click_act)
        == "move 540,103\nclick"
    )
    type_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="SecretPass1234")
    assert _format_proposal_atomic_action({}, type_act) == "text SecretPass1234"
    assert (
        _format_proposal_atomic_action(
            {
                "raw_text": 'Click submit after typing SecretPass1234 into alice@corp.com\n{"action":"type_text","text":"SecretPass1234"}'
            },
            type_act,
        )
        == "text SecretPass1234"
    )
    assert _format_proposal_atomic_action({}, DesktopAction(kind=ActionKind.DONE)) == "stop"
    assert (
        _format_proposal_atomic_action(
            {"raw_text": "<|silent|>"},
            DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
        )
        == "silent"
    )
    # Compact Skydive-17 syntax normalizes cleanly and bare CR in JSON ask reason cannot inject fake lines.
    assert (
        _format_proposal_atomic_action(
            {"raw_text": "move200,250\nclick"},
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 250)),
        )
        == "move 200,250\nclick"
    )
    ask_cr = DesktopAction(kind=ActionKind.ASK, reason="TEST\rclick ASKR_PRIVATE")
    ask_atomic = _format_proposal_atomic_action({}, ask_cr)
    assert "\n" not in ask_atomic and "\r" not in ask_atomic
    assert ask_atomic == "confirm 5000 500,500 : TEST click ASKR_PRIVATE"

    # Privacy redaction: verbose keeps typed text; default parses Skydive-17 strictly,
    # redacts text/confirm notes (including tight `:NOTE` and spaced coords), and drops prose/malformed lines.
    raw_ev = {
        "kind": "step.proposal",
        "run_id": 1,
        "step": 2,
        "action_id": "a2",
        "model": "AURA_2",
        "action": type_act.to_dict(),
        "atomic_action": (
            "move200,250\n"
            "move 540,103\n"
            "click\n"
            "text SecretPass1234\n"
            "confirm 3000 100,200:REVIEW_ONLY\n"
            "confirm 3000 100, 200 : HIDDEN_SPACE\n"
            "confirm 5000 500,500 : secret\n"
            "confirm : MyBankPIN_4321\n"
            "Click submit after typing SecretPass1234\n"
            "Wait for 2FA token 847291\n"
            "unknown_note leaked\n"
            "<|silent|>"
        ),
    }
    safe_ev = _sanitize_trace_event(raw_ev, verbose=False)
    assert safe_ev["atomic_action"] == (
        "move 200,250\n"
        "move 540,103\n"
        "click\n"
        "text <14 chars>\n"
        "confirm 3000 100,200\n"
        "confirm 3000 100,200\n"
        "confirm 5000 500,500\n"
        "silent"
    )
    safe_dump = json.dumps(safe_ev, ensure_ascii=False)
    for forbidden in (
        "SecretPass1234",
        "REVIEW_ONLY",
        "HIDDEN_SPACE",
        "secret",
        "MyBankPIN_4321",
        "847291",
        "leaked",
    ):
        assert forbidden not in safe_dump

    ask_safe = _sanitize_trace_event(
        {
            "kind": "step.proposal",
            "run_id": 1,
            "step": 3,
            "action": ask_cr.to_dict(),
            "atomic_action": ask_atomic,
        },
        verbose=False,
    )
    assert ask_safe["atomic_action"] == "confirm 5000 500,500"
    assert "ASKR_PRIVATE" not in json.dumps(ask_safe, ensure_ascii=False)

    # Unicode line separator (\u2028) inside a text payload must stay part of the text line,
    # never splitting out a spurious second command in default non-verbose trace mode.
    uni_safe = _sanitize_trace_event(
        {
            "kind": "step.proposal",
            "run_id": 1,
            "step": 4,
            "action": DesktopAction(
                kind=ActionKind.TYPE_TEXT, text="Queue\u2028wait 314159"
            ).to_dict(),
            "atomic_action": "text Queue\u2028wait 314159",
        },
        verbose=False,
    )
    assert uni_safe["atomic_action"] == "text <17 chars>"
    assert "314159" not in json.dumps(uni_safe, ensure_ascii=False)

    verb_ev = _sanitize_trace_event(raw_ev, verbose=True)
    assert "text SecretPass1234" in verb_ev["atomic_action"]


def test_api_capture_exclusions_auth_validation_and_dead_pid_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_CAPTURE_EXCLUDE_PID", raising=False)
    app = create_ui_app(state_dir=tmp_path, virtual_runtime=True, ui_token="cap-secret")
    headers = {"X-MySky-UI-Token": "cap-secret"}
    with TestClient(app) as client:
        # 1. Requires UI token.
        unauth = client.post("/api/capture-exclusions", json={"window_ids": [101], "owner_pid": 1})
        assert unauth.status_code == 401

        # 2. Strict schema validation rejects extra fields, booleans, non-positive IDs, and >32 entries.
        for bad_payload in (
            {"window_ids": [True]},
            {"window_ids": [0]},
            {"window_ids": list(range(1, 34))},
            {"owner_pid": True},
            {"owner_pid": 0},
            {"window_ids": [101], "unexpected": 1},
        ):
            bad_resp = client.post("/api/capture-exclusions", headers=headers, json=bad_payload)
            assert bad_resp.status_code == 422

        # 3. Valid registration stores deduplicated sorted window_ids and live owner_pid.
        live_pid = os.getpid()
        ok_resp = client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [303, 101, 303], "owner_pid": live_pid},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {"ok": True, "window_ids": [101, 303], "owner_pid": live_pid}
        hub = app.state.mysky_ui_hub
        assert hub.capture_exclusions() == (frozenset({101, 303}), frozenset({live_pid}))

        # 4. Dead owner_pid automatically clears stale exclusions on query.
        def _fake_dead_kill(pid: int, sig: int) -> None:
            if pid == live_pid and sig == 0:
                raise ProcessLookupError
            raise AssertionError(f"unexpected kill({pid}, {sig})")

        monkeypatch.setattr("mysky.ui_server.os.kill", _fake_dead_kill)
        assert hub.capture_exclusions() == (frozenset(), frozenset())

        # 5. Explicit clear resets both fields cleanly.
        monkeypatch.undo()
        client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [202], "owner_pid": live_pid},
        )
        clear_resp = client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [], "owner_pid": None},
        )
        assert clear_resp.status_code == 200
        assert clear_resp.json() == {"ok": True, "window_ids": [], "owner_pid": None}
        assert hub.capture_exclusions() == (frozenset(), frozenset())
