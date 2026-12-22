"""Comprehensive tests for MySky local UI daemon security, lifecycle, confirmations, and audio relay."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import stat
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
            assert stat.S_IMODE(trace_files[-1].stat().st_mode) == 0o600
            entries = [
                json.loads(line)
                for line in trace_files[-1].read_text(encoding="utf-8").splitlines()
            ]
            assert entries[0]["event"] == "run.start"
            assert "goal" not in entries[0]
            assert any(e["event"] == "step" and e["action_kind"] == "click" for e in entries)
            assert entries[-1]["event"] == "run.end" and entries[-1]["completed"] is True

        # Audio WS proxy streams synthetic speech and returns final stop transcript.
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
async def test_ui_single_brain_duplex_probe_no_mode_exposure_and_e2e_run(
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

    # 2. Live gateway probe + E2E single-brain AURA Skydive-17 run via UiControlHub.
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

            # Verify /api/gateway/probe returns clean single-brain metadata without mode fields.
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
    #    /ws/audio on the SAME socket once the task ends (Neon B4).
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
    """Astra P1-C + Neon B4: voice_auto_send=False sends auto_steer=False; missing upstream /ws/audio reports explicit error."""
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
            UiSettingsPatch(expected_revision=cur_rev, voice_auto_send=False)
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

    rep_default = desktop_mod.doctor_checks()
    assert rep_default["local_asr_ready"] is False
    assert rep_default["local_asr_detail"] == "未找到本机 SenseVoice 模型文件"
    assert seen_dirs == [custom_model_dir]
    assert not any("local ASR" in w for w in rep_default["warnings"])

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
