from __future__ import annotations

import asyncio
import csv
import json
import pathlib
import time
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bricks.extensions.xai_inspector import summarize_xai_explanations
from core.config import load_chimera_config
from core.process_a_runner import ProcessARunner
from core.runtime import SessionReplayer, apply_thread_caps
from core.schemas import (
    AudioEventType,
    AudioPacket,
    TextDomain,
    TypistBiometricPacket,
    VisionPacket,
)
from ui.layout_manager import LayoutManager


class KillSwitchUpdateRequest(BaseModel):
    internal_mic_on: Optional[bool] = None
    webcam_on: Optional[bool] = None
    degraded_transducer_on: Optional[bool] = None
    keyboard_input_on: Optional[bool] = None
    synthetic_noise_level: Optional[float] = None
    pnc_bricks: Optional[Dict[str, bool]] = None


class ModeRequest(BaseModel):
    mode: str  # "live" | "replay"


class LayoutRequest(BaseModel):
    preset: str


class EnrollTypistRequest(BaseModel):
    user_id: str = "user_01"
    n_samples: int = 50
    eer_threshold: float = 0.34


class ChimeraMissionControlState:
    def __init__(
        self,
        udp_cmd_port: Optional[int] = None,
        layout_path: pathlib.Path = pathlib.Path("ui_layout.json"),
    ) -> None:
        cfg = load_chimera_config()
        apply_thread_caps(cfg.project.thread_caps.omp_num_threads, cfg.project.thread_caps.torch_num_threads)
        self.cfg = cfg
        self.runner = ProcessARunner(cfg=cfg, udp_cmd_port=udp_cmd_port)
        self.layout = LayoutManager(path=layout_path)
        self.mode: str = cfg.project.mode
        self.last_tick: Dict[str, Any] = {}
        self.xai_enabled: bool = True
        self.replay_index: int = 0

    def trigger_storyboard(self, scenario: str) -> Dict[str, Any]:
        if scenario == "normal_drive":
            self.runner.kill_switches.update(internal_mic_on=True, webcam_on=True, synthetic_noise_level=0.0)
            a = AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.91}])
            v = VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.89, blink_liveness=True)
            b = TypistBiometricPacket(user_id="user_01", cosine_distance=0.17, is_genuine_candidate=True)
        elif scenario == "impostor_check":
            self.runner.kill_switches.update(internal_mic_on=True, webcam_on=True, synthetic_noise_level=0.0)
            a = AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}])
            v = VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90, blink_liveness=True)
            b = TypistBiometricPacket(user_id="impostor_01", cosine_distance=0.69, is_genuine_candidate=False)
        elif scenario == "kill_mic_lip_recovery":
            self.runner.kill_switches.update(internal_mic_on=False, webcam_on=True, synthetic_noise_level=0.0)
            a = AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}])
            v = VisionPacket(face_present=True, lip_viseme_cmd="LEFT", lip_cmd_confidence=0.88, blink_liveness=True)
            b = TypistBiometricPacket(user_id="user_01", cosine_distance=0.18, is_genuine_candidate=True)
        elif scenario == "max_noise_abstain":
            self.runner.kill_switches.update(internal_mic_on=True, webcam_on=True, synthetic_noise_level=0.78)
            a = AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.90}])
            v = VisionPacket(face_present=True, lip_viseme_cmd="WALK", lip_cmd_confidence=0.90, blink_liveness=True)
            b = TypistBiometricPacket(user_id="user_01", cosine_distance=0.19, is_genuine_candidate=True)
        else:
            raise HTTPException(status_code=404, detail=f"Unknown storyboard scenario: {scenario}")

        res = self.runner.process_tick(a, v, b, requested_domain=TextDomain.ROBOT_COMMAND)
        self.last_tick = res
        return self.build_payload()

    def build_payload(self) -> Dict[str, Any]:
        snap = self.runner.bus.get_snapshot()
        bs = np.zeros(52, dtype=np.float32)
        bs[25] = 0.72 if snap["vision"].get("face_present") else 0.05
        xai = summarize_xai_explanations(bs) if self.xai_enabled else {}
        return {
            "mode": self.mode,
            "kill_switches": self.runner.kill_switches.snapshot().to_dict(),
            "enabled_bricks": self.runner.enabled_bricks,
            "fsm_mode": self.runner.fsm.current_mode.value,
            "layout": self.layout.load(),
            "telemetry": snap,
            "xai": xai,
        }


def create_app(state: Optional[ChimeraMissionControlState] = None) -> FastAPI:
    app = FastAPI(title="Project CHIMERA Mission Control", version="2.0.0")
    mc = state or ChimeraMissionControlState()
    app.state.mc = mc

    dash_dir = pathlib.Path("ui/dashboard")
    if dash_dir.exists():
        app.mount("/static", StaticFiles(directory=str(dash_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def root_index() -> Any:
        idx = dash_dir / "index.html"
        if idx.exists():
            return FileResponse(str(idx))
        return HTMLResponse("<h1>Project CHIMERA Mission Control</h1>")

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "mode": mc.mode, "fsm_mode": mc.runner.fsm.current_mode.value}

    @app.get("/api/snapshot")
    def snapshot() -> Dict[str, Any]:
        return mc.build_payload()

    @app.post("/api/kill_switches")
    def update_switches(req: KillSwitchUpdateRequest) -> Dict[str, Any]:
        mc.runner.kill_switches.update(
            internal_mic_on=req.internal_mic_on,
            webcam_on=req.webcam_on,
            degraded_transducer_on=req.degraded_transducer_on,
            keyboard_input_on=req.keyboard_input_on,
            synthetic_noise_level=req.synthetic_noise_level,
        )
        if req.pnc_bricks:
            mc.runner.set_pnc_profile(**req.pnc_bricks)
        return mc.build_payload()

    @app.post("/api/storyboard/{scenario}")
    def storyboard(scenario: str) -> Dict[str, Any]:
        return mc.trigger_storyboard(scenario)

    @app.post("/api/mode")
    def set_mode(req: ModeRequest) -> Dict[str, Any]:
        if req.mode not in ("live", "replay"):
            raise HTTPException(status_code=400, detail="mode must be 'live' or 'replay'")
        mc.mode = req.mode
        if req.mode == "replay":
            records = SessionReplayer(mc.cfg.project.replay_session_path).read_records()
            if records:
                rec = records[mc.replay_index % len(records)]
                mc.replay_index += 1
                payload = mc.build_payload()
                payload["replayed_record"] = rec
                return payload
        return mc.build_payload()

    @app.post("/api/layout")
    def set_layout(req: LayoutRequest) -> Dict[str, Any]:
        try:
            mc.layout.apply_preset(req.preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return mc.build_payload()

    @app.post("/api/enroll_typist")
    def enroll_typist(req: EnrollTypistRequest) -> Dict[str, Any]:
        prof_path = pathlib.Path("bricks/brick1_acoustic_key_id/brick1_profile.json")
        centroid = np.ones(128, dtype=np.float32)
        centroid = (centroid / np.linalg.norm(centroid)).tolist()
        profile = {
            "user_id": req.user_id,
            "n_samples": req.n_samples,
            "eer_threshold": req.eer_threshold,
            "enrolled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "master_centroid_128d": centroid,
        }
        prof_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        return {"enrolled": True, "profile_path": str(prof_path), "user_id": req.user_id}

    @app.post("/api/export_report")
    def export_report() -> Dict[str, Any]:
        out_dir = pathlib.Path("experiments/system_pnc_integration/session_exports")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        csv_path = out_dir / f"session_{stamp}.csv"
        snap = mc.runner.bus.get_snapshot()
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp_ns", "fsm_mode", "winning_channel", "routed_cmd", "answer_confidence", "abstain", "bio_freeze"])
            writer.writerow([
                snap["timestamp_ns"],
                mc.runner.fsm.current_mode.value,
                snap["router"]["winning_channel"],
                snap["router"]["routed_cmd"],
                snap["router"]["answer_confidence"],
                snap["router"]["abstain"],
                snap["flybrain"]["bio_freeze"],
            ])
        return {"exported": True, "csv_path": str(csv_path)}

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(mc.build_payload())
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.2)
                    if msg.get("type") == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    continue
        except WebSocketDisconnect:
            return

    return app


app = create_app()
