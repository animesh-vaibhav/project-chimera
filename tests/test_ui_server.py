from __future__ import annotations

import pathlib
import tempfile
import unittest

from ui.layout_manager import ALL_PANELS, LAYOUT_PRESETS, LayoutManager
from ui.server import (
    ChimeraMissionControlState,
    EnrollTypistRequest,
    KillSwitchUpdateRequest,
    LayoutRequest,
    ModeRequest,
    create_app,
)


class TestUIServer(unittest.TestCase):
    def test_layout_presets_and_mission_control_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lay_path = pathlib.Path(tmp) / "ui_layout.json"
            lm = LayoutManager(path=lay_path)
            loaded = lm.load()
            self.assertEqual(len(loaded["visible_panels"]), len(ALL_PANELS))
            self.assertEqual(len(LAYOUT_PRESETS), 4)
            exec_lay = lm.apply_preset("executive_showcase")
            self.assertEqual(len(exec_lay["visible_panels"]), 3)

            state = ChimeraMissionControlState(layout_path=lay_path)
            app = create_app(state=state)
            routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

            self.assertEqual(routes["/api/health"]()["status"], "ok")
            sb_norm = routes["/api/storyboard/{scenario}"]("normal_drive")
            self.assertEqual(sb_norm["telemetry"]["router"]["routed_cmd"], "WALK")

            sb_imp = routes["/api/storyboard/{scenario}"]("impostor_check")
            self.assertTrue(sb_imp["telemetry"]["flybrain"]["bio_freeze"])

            sb_lip = routes["/api/storyboard/{scenario}"]("kill_mic_lip_recovery")
            self.assertEqual(sb_lip["telemetry"]["router"]["winning_channel"], "LIP_KINEMATIC")

            sb_abs = routes["/api/storyboard/{scenario}"]("max_noise_abstain")
            self.assertTrue(sb_abs["telemetry"]["router"]["abstain"])

            sw = routes["/api/kill_switches"](KillSwitchUpdateRequest(internal_mic_on=False, synthetic_noise_level=0.5))
            self.assertFalse(sw["kill_switches"]["internal_mic_on"])

            lay_res = routes["/api/layout"](LayoutRequest(preset="neuroscience_lab"))
            self.assertEqual(lay_res["layout"]["active_preset"], "neuroscience_lab")

            mode_res = routes["/api/mode"](ModeRequest(mode="replay"))
            self.assertEqual(mode_res["mode"], "replay")
            self.assertIn("replayed_record", mode_res)

    def test_asgi_http_and_websocket_protocol(self) -> None:
        import asyncio
        import json

        with tempfile.TemporaryDirectory() as tmp:
            lay_path = pathlib.Path(tmp) / "ui_layout.json"
            app = create_app(state=ChimeraMissionControlState(layout_path=lay_path))

            async def _call_http(method: str, path: str, body: bytes = b"") -> tuple[int, bytes]:
                sent = []
                in_msgs = [{"type": "http.request", "body": body, "more_body": False}]
                done_evt = asyncio.Event()

                async def receive():
                    if in_msgs:
                        return in_msgs.pop(0)
                    await done_evt.wait()
                    return {"type": "http.disconnect"}

                async def send(msg):
                    sent.append(msg)
                    if msg["type"] == "http.response.body" and not msg.get("more_body", False):
                        done_evt.set()

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": method,
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")] if body else [],
                    "client": ("127.0.0.1", 50000),
                    "server": ("127.0.0.1", 8765),
                }
                await app(scope, receive, send)
                status = next(m["status"] for m in sent if m["type"] == "http.response.start")
                payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
                return status, payload

            async def _call_ws() -> dict:
                in_q: asyncio.Queue = asyncio.Queue()
                await in_q.put({"type": "websocket.connect"})
                out_msgs = []

                async def receive():
                    return await in_q.get()

                async def send(msg):
                    out_msgs.append(msg)
                    if msg["type"] == "websocket.send":
                        await in_q.put({"type": "websocket.disconnect", "code": 1000})

                scope = {
                    "type": "websocket",
                    "asgi": {"version": "3.0"},
                    "scheme": "ws",
                    "path": "/ws/telemetry",
                    "raw_path": b"/ws/telemetry",
                    "query_string": b"",
                    "headers": [],
                    "client": ("127.0.0.1", 50001),
                    "server": ("127.0.0.1", 8765),
                }
                await app(scope, receive, send)
                ws_text = next(m["text"] for m in out_msgs if m["type"] == "websocket.send")
                return json.loads(ws_text)

            async def _run_all():
                st_h, b_h = await _call_http("GET", "/api/health")
                self.assertEqual(st_h, 200)
                self.assertEqual(json.loads(b_h)["status"], "ok")

                st_idx, b_idx = await _call_http("GET", "/")
                self.assertEqual(st_idx, 200)
                self.assertIn(b"PROJECT CHIMERA", b_idx)

                st_sb, b_sb = await _call_http("POST", "/api/storyboard/impostor_check")
                self.assertEqual(st_sb, 200)
                self.assertTrue(json.loads(b_sb)["telemetry"]["flybrain"]["bio_freeze"])

                ws_payload = await _call_ws()
                self.assertEqual(ws_payload["fsm_mode"], "BIO_FREEZE")

            asyncio.run(_run_all())
