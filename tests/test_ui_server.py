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
