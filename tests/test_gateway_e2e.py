"""End-to-end tests for FastAPI gateway HTTP/WS endpoints, audio stream, and MySkyController."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace

import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient

from mysky.audio import MockASRBackend
from mysky.client import MySkyController
from mysky.config import AppSettings
from mysky.gateway import create_gateway_app
from mysky.runtime import VirtualDesktopRuntime


def test_gateway_http_health_and_stateless_plan_with_auth() -> None:
    cfg = AppSettings()
    cfg = replace(
        cfg,
        gateway=replace(cfg.gateway, auth_token="unit-test-token"),
        model=replace(cfg.model, provider="mock"),
    )
    app = create_gateway_app(cfg)
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    rt = VirtualDesktopRuntime()
    frame = rt.capture_frame(1)
    body = {
        "goal": "Click CONFIRM",
        "image_b64": base64.b64encode(frame.jpeg_bytes).decode("ascii"),
        "width": frame.width,
        "height": frame.height,
    }
    unauth = client.post("/v1/plan", json=body)
    assert unauth.status_code == 401

    ok = client.post("/v1/plan", json=body, headers={"Authorization": "Bearer unit-test-token"})
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["action"]["action"] == "click"
    assert payload["action"]["x"] == 500


def test_gateway_audio_ws_emits_barge_in_and_transcript() -> None:
    cfg = AppSettings()
    app = create_gateway_app(cfg, asr=MockASRBackend(["停下"]))
    client = TestClient(app)

    t = np.arange(int(16000 * 0.35), dtype=np.float32) / 16000.0
    speech = (
        np.clip(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )

    with client.websocket_connect("/ws/audio") as ws:
        ws.send_json({"type": "state", "active": True})
        ws.send_bytes(speech)
        ev1 = ws.receive_json()
        assert ev1["type"] == "barge_in"
        ws.send_json({"type": "flush"})
        ev2 = ws.receive_json()
        assert ev2["type"] == "transcript.final"
        assert ev2["text"] == "停下"
        assert ev2["is_stop"] is True


@pytest.mark.asyncio
async def test_controller_e2e_against_live_uvicorn_gateway() -> None:
    cfg = AppSettings()
    cfg = replace(
        cfg,
        model=replace(cfg.model, provider="mock"),
        safety=replace(cfg.safety, mode="autonomous"),
    )
    app = create_gateway_app(cfg)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        rt = VirtualDesktopRuntime()
        ctrl = MySkyController(rt, cfg)
        summary = await ctrl.run_goal(
            "Click CONFIRM", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        assert summary.completed is True
        assert summary.steps == 2
        assert rt.buttons[0].clicked_count == 1
    finally:
        server.should_exit = True
        await task
