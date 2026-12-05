from __future__ import annotations

import json
import pathlib
from typing import Dict, List

ALL_PANELS: List[str] = [
    "arena_viewport",
    "kill_switch_pnc",
    "acoustic_denoiser",
    "lip_rppg_monitor",
    "biometric_radar",
    "laya_router_console",
    "connectome_snn_raster",
]

LAYOUT_PRESETS: Dict[str, List[str]] = {
    "executive_showcase": ["arena_viewport", "kill_switch_pnc", "laya_router_console"],
    "cybersecurity_auditor": ["kill_switch_pnc", "acoustic_denoiser", "biometric_radar", "laya_router_console"],
    "neuroscience_lab": ["arena_viewport", "connectome_snn_raster", "laya_router_console"],
    "full_engineering": list(ALL_PANELS),
}


class LayoutManager:
    """Persist modular 7-panel Mission Control layouts & 4 presets to ui_layout.json."""

    def __init__(self, path: pathlib.Path = pathlib.Path("ui_layout.json")) -> None:
        self.path = pathlib.Path(path)

    def load(self) -> Dict[str, object]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        default = {
            "active_preset": "full_engineering",
            "visible_panels": LAYOUT_PRESETS["full_engineering"],
            "presets": LAYOUT_PRESETS,
        }
        self.save(default)
        return default

    def save(self, data: Dict[str, object]) -> None:
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def apply_preset(self, preset_name: str) -> Dict[str, object]:
        if preset_name not in LAYOUT_PRESETS:
            raise ValueError(f"Unknown layout preset: {preset_name}")
        data = {
            "active_preset": preset_name,
            "visible_panels": LAYOUT_PRESETS[preset_name],
            "presets": LAYOUT_PRESETS,
        }
        self.save(data)
        return data
