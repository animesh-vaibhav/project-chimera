from __future__ import annotations

import argparse
import ctypes
import json
import pathlib
import sys
import tempfile
import time
from ctypes import wintypes
from typing import Dict

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick6_neuromechfly.process_b_runner import ProcessBRunner
from core.process_a_runner import ProcessARunner
from core.schemas import AudioEventType, AudioPacket, TypistBiometricPacket, VisionPacket


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_rss_mb() -> float:
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    hproc = k32.GetCurrentProcess()
    ok = k32.K32GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb)
    if not ok:
        return 0.0
    return float(pmc.WorkingSetSize / (1024.0 * 1024.0))


def run_stress_check(
    ticks: int = 300,
    out_path: pathlib.Path = pathlib.Path("experiments/system_pnc_integration/stress_metrics.json"),
) -> Dict[str, object]:
    proc_b = ProcessBRunner(cmd_port=0, use_mujoco=False, stale_timeout_s=0.5)
    proc_b.init_simulation()
    rss_start = get_process_rss_mb()
    lat_ms = []
    with tempfile.TemporaryDirectory() as tmp:
        proc_a = ProcessARunner(udp_cmd_port=proc_b.actual_cmd_port, harvester_path=pathlib.Path(tmp) / "q.jsonl")
        try:
            for i in range(ticks):
                mode = i % 4
                if mode == 1:
                    proc_a.kill_switches.update(internal_mic_on=False, synthetic_noise_level=0.0)
                elif mode == 2:
                    proc_a.kill_switches.update(internal_mic_on=True, synthetic_noise_level=0.78)
                else:
                    proc_a.kill_switches.update(internal_mic_on=True, synthetic_noise_level=0.0)

                bio = TypistBiometricPacket(
                    user_id="impostor" if mode == 3 else "user_01",
                    cosine_distance=0.65 if mode == 3 else 0.16,
                    is_genuine_candidate=(mode != 3),
                )
                out = proc_a.process_tick(
                    AudioPacket(event_type=AudioEventType.KEYSTROKE, key_token="WALK", top_k=[{"token": "WALK", "probability": 0.9}]),
                    VisionPacket(face_present=True, lip_viseme_cmd="LEFT", lip_cmd_confidence=0.88),
                    bio,
                )
                proc_b.step_once(dt_s=0.02)
                lat_ms.append(float(out["tick_latency_ms"]))
        finally:
            proc_a.close()
            proc_b.close()

    rss_end = get_process_rss_mb()
    summary = {
        "ticks": ticks,
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "rss_growth_mb": round(rss_end - rss_start, 2),
        "under_10gb_budget": bool(rss_end < 10240.0),
        "tick_p50_ms": float(np.percentile(lat_ms, 50)),
        "tick_p95_ms": float(np.percentile(lat_ms, 95)),
        "tick_p99_ms": float(np.percentile(lat_ms, 99)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CHIMERA Process A + Process B stability & RAM soak check.")
    parser.add_argument("--ticks", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(run_stress_check(ticks=args.ticks), indent=2))
