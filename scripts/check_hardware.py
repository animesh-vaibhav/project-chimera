from __future__ import annotations

import json
import pathlib
import platform
import sys
from typing import Any, Dict

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from core.runtime import apply_thread_caps


def collect_hardware_report(probe_live_devices: bool = False) -> Dict[str, Any]:
    """Verify Python 3.12, ORT DirectML, MediaPipe bundle, FlyGym, and optionally mic/webcam."""
    caps = apply_thread_caps(2, 2, 2)
    report: Dict[str, Any] = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "thread_caps": caps,
        "checks": {},
    }

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        report["checks"]["onnxruntime"] = {
            "ok": "DmlExecutionProvider" in providers or "CPUExecutionProvider" in providers,
            "version": ort.__version__,
            "providers": providers,
        }
    except Exception as exc:
        report["checks"]["onnxruntime"] = {"ok": False, "error": repr(exc)}

    try:
        import mediapipe as mp

        bundle = pathlib.Path("assets/face_landmarker.task")
        report["checks"]["mediapipe"] = {
            "ok": bundle.exists(),
            "version": mp.__version__,
            "asset_exists": bundle.exists(),
            "asset_bytes": bundle.stat().st_size if bundle.exists() else 0,
        }
    except Exception as exc:
        report["checks"]["mediapipe"] = {"ok": False, "error": repr(exc)}

    try:
        import flygym
        import mujoco

        report["checks"]["flygym_mujoco"] = {
            "ok": hasattr(flygym, "Simulation"),
            "mujoco_version": mujoco.__version__,
        }
    except Exception as exc:
        report["checks"]["flygym_mujoco"] = {"ok": False, "error": repr(exc)}

    if probe_live_devices:
        try:
            import sounddevice as sd

            devs = [
                {"index": i, "name": d["name"], "channels": d["max_input_channels"], "sr": d["default_samplerate"]}
                for i, d in enumerate(sd.query_devices())
                if d["max_input_channels"] > 0 and d["max_input_channels"] >= 2
            ]
            report["checks"]["audio_inputs"] = {"ok": len(devs) > 0, "stereo_devices": len(devs)}
        except Exception as exc:
            report["checks"]["audio_inputs"] = {"ok": False, "error": repr(exc)}

        try:
            import cv2

            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            opened = bool(cap.isOpened())
            dims = (
                [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
                if opened
                else [0, 0]
            )
            cap.release()
            report["checks"]["webcam"] = {"ok": opened, "resolution": dims}
        except Exception as exc:
            report["checks"]["webcam"] = {"ok": False, "error": repr(exc)}

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify CHIMERA hardware and runtime readiness.")
    parser.add_argument("--probe-devices", action="store_true", help="Probe live microphone and webcam devices.")
    args = parser.parse_args()
    rep = collect_hardware_report(probe_live_devices=args.probe_devices)
    print(json.dumps(rep, indent=2))
