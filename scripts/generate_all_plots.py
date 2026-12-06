from __future__ import annotations

import json
import pathlib
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _save_300dpi(fig: plt.Figure, out_base: pathlib.Path) -> List[str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    svg = out_base.with_suffix(".svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    return [str(png), str(svg)]


def _read_json(path: pathlib.Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def generate_all_verified_plots() -> List[str]:
    """Generate 300-DPI PNG + SVG figures strictly from verified experiment JSON/JSONL artifacts."""
    created: List[str] = []

    # 1. Brick 1: v2_clean 3-epoch baseline + Silence-Only Control
    b1 = _read_json(pathlib.Path("experiments/brick1_acoustic_key_id/baseline_v2clean_metrics.json"))
    if b1:
        fig, ax = plt.subplots(figsize=(6, 4))
        names = ["Test Top-1", "Test Top-3", "Silence Ctrl\n(Target ~0.50)"]
        vals = [
            float(b1.get("test_accuracy", 0.0)),
            float(b1.get("test_top3_accuracy", 0.0)),
            float(b1.get("silence_control", {}).get("accuracy", 0.0)),  # type: ignore[union-attr]
        ]
        ax.bar(names, vals, color=["#1f77b4", "#2ca02c", "#7f7f7f"])
        ax.axhline(0.50, color="#d62728", linestyle="--", label="Chance Baseline (0.50)")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Accuracy / Score")
        ax.set_title("Brick 1 v2_clean 3-Epoch CPU Baseline & Silence Control")
        ax.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick1_acoustic_key_id/fig_brick1_baseline_and_silence")))

    # 1b. Brick 1 Real Recording Diagnostic: Aligned Waveform + 128-bin Log-Mel Spectrogram
    slices_dir = pathlib.Path("data/brick1_audio/slices")
    if slices_dir.exists():
        sample_npz = None
        peak_indices = []
        for fp in sorted(slices_dir.glob("keystroke_*.npz")):
            with np.load(fp, allow_pickle=False) as d:
                a = d["audio"]
                pk = int(np.argmax(np.sum(a ** 2, axis=1)))
                peak_indices.append(pk)
                if sample_npz is None and 1240 <= pk <= 1640 and float(np.max(np.abs(a))) >= 0.08:
                    sample_npz = (fp.name, str(d["label"]), a.copy())

        if sample_npz is not None:
            from bricks.brick1_acoustic_key_id.features import extract_single_feature_3ch

            fname, lbl, wave = sample_npz
            mel3 = extract_single_feature_3ch(wave, mode="mel")
            t_ms = np.arange(len(wave)) / 48.0
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.2))
            ax1.plot(t_ms, wave[:, 0], label="Left (48 kHz)", alpha=0.85, linewidth=0.7)
            ax1.plot(t_ms, wave[:, 1], label="Right (48 kHz)", alpha=0.75, linewidth=0.7)
            ax1.axvline(30.0, color="#d62728", linestyle="--", label="30 ms Pre-Peak Marker")
            ax1.set_xlabel("Time (ms)")
            ax1.set_ylabel("Normalized Amplitude")
            ax1.set_title(f"Brick 1 Real Aligned Keystroke ('{lbl}'): {fname}")
            ax1.legend(loc="upper right")

            im = ax2.imshow(mel3[0], origin="lower", aspect="auto", cmap="magma", extent=[0, 250, 0, 128])
            ax2.set_xlabel("Time (ms)")
            ax2.set_ylabel("Mel Bin (0-127)")
            ax2.set_title("Left-Channel 128-Bin Log-Mel Spectrogram (dB)")
            fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
            created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick1_acoustic_key_id/fig_brick1_real_waveform_and_mel")))

        if peak_indices:
            pk_arr = np.array(peak_indices, dtype=np.int32)
            n_aligned = int(np.sum((pk_arr >= 1240) & (pk_arr <= 1640)))
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            ax.hist(pk_arr / 48.0, bins=40, color="#1f77b4", edgecolor="#0d1117", alpha=0.85)
            ax.axvspan(1240 / 48.0, 1640 / 48.0, color="#2ca02c", alpha=0.25, label=f"Aligned 30ms+/-4ms ({n_aligned}/{len(pk_arr)})")
            ax.set_xlabel("Peak Energy Offset Inside 250 ms Slice (ms)")
            ax.set_ylabel("Slice Count")
            ax.set_title("Brick 1 Real v2.0 Dataset Alignment Forensic Audit (n=3,998)")
            ax.legend()
            created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick1_acoustic_key_id/fig_brick1_v2_alignment_audit")))

    # 2. Brick 2: Synthetic 1D-TCN Split Performance & CPU Latency
    b2 = _read_json(pathlib.Path("experiments/brick2_visual_lips_rppg/baseline_metrics.json"))
    if b2:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.bar(
            ["Synth Test Acc", "Synth Macro-F1"],
            [float(b2.get("synthetic_test_accuracy", 0.0)), float(b2.get("synthetic_test_macro_f1", 0.0))],
            color=["#1f77b4", "#17becf"],
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"Brick 2 1D-TCN (p95={float(b2.get('tcn_cpu_p95_ms', 0.0)):.2f} ms)")
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick2_visual_lips_rppg/fig_brick2_tcn_summary")))

    # 3. Brick 3: SI-SDR Comparison (Degraded vs Wiener vs UNet1D)
    b3 = _read_json(pathlib.Path("experiments/brick3_low_snr_restorer/baseline_metrics.json"))
    if b3:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = [
            float(b3.get("degraded_sisdr_db", 0.0)),
            float(b3.get("wiener_sisdr_db", 0.0)),
            float(b3.get("unet1d_sisdr_db", 0.0)),
        ]
        ax.bar(["Degraded Input", "Wiener Baseline", "1D U-Net Restorer"], bars, color=["#d62728", "#ff7f0e", "#2ca02c"])
        ax.set_ylabel("SI-SDR (dB)")
        ax.set_title(f"Brick 3 16 kHz Restoration (CPU RTF p95={float(b3.get('cpu_rtf_p95', 0.0)):.4f})")
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick3_low_snr_restorer/fig_brick3_sisdr_comparison")))

    # 4. Brick 4: Before/After Scalar Temperature Calibration (ECE & NLL)
    b4 = _read_json(pathlib.Path("experiments/brick4_laya_router/baseline_metrics.json"))
    if b4:
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(2)
        w = 0.35
        ax.bar(x - w / 2, [float(b4.get("ece_before", 0.0)), float(b4.get("nll_before", 0.0))], width=w, label="Before T*", color="#d62728")
        ax.bar(x + w / 2, [float(b4.get("ece_after", 0.0)), float(b4.get("nll_after", 0.0))], width=w, label="After T*", color="#2ca02c")
        ax.set_xticks(x)
        ax.set_xticklabels(["ECE (10-bin)", "NLL"])
        ax.set_title(f"Brick 4 Temperature Scaling (T*={float(b4.get('temperature_star', 1.0)):.2f})")
        ax.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick4_laya_router/fig_brick4_calibration_ece_nll")))

    # 5. Brick 5: 10-Seed Connectome vs Maslov-Sneppen Null vs MLP Dropout Survival Curve
    b5 = _read_json(pathlib.Path("experiments/brick5_flybrain_snn/baseline_metrics.json"))
    if b5 and "ablation" in b5:
        per_lvl = b5["ablation"]["per_level"]  # type: ignore[index]
        drops = [row["dropout"] * 100.0 for row in per_lvl]
        real_m = [row["real_mean"] for row in per_lvl]
        null_m = [row["null_mean"] for row in per_lvl]
        mlp_m = [row["mlp_mean"] for row in per_lvl]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(drops, real_m, "o-", label="Real Sub-Connectome (2400n)", color="#2ca02c")
        ax.plot(drops, null_m, "s--", label="Maslov-Sneppen Null", color="#d62728")
        ax.plot(drops, mlp_m, "^:", label="MLP Baseline (16-d)", color="#1f77b4")
        ax.set_xlabel("Spike / Input Dropout (%)")
        ax.set_ylabel("Pathway Selectivity / Margin")
        ax.set_title(f"Brick 5 Topology Ablation (10 seeds, Wilcoxon p={b5['ablation']['wilcoxon_p_real_vs_null']:.2e})")  # type: ignore[index]
        ax.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick5_flybrain_snn/fig_brick5_topology_ablation")))

    # 6. Brick 6 & System: Latency Percentiles & RSS Memory Budget
    b6 = _read_json(pathlib.Path("experiments/brick6_neuromechfly/baseline_metrics.json"))
    sys_m = _read_json(pathlib.Path("experiments/system_pnc_integration/stress_metrics.json"))
    if b6 or sys_m:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        labels, vals = [], []
        if b6:
            labels.extend(["Brick 6 MuJoCo\nStep p95", "UDP Bio-Freeze\nLatency"])
            vals.extend([float(b6.get("step_p95_ms", 0.0)), float(b6.get("udp_freeze_latency_ms", 0.0))])
        if sys_m:
            labels.extend(["Process A+B\nTick p50", "Process A+B\nTick p99"])
            vals.extend([float(sys_m.get("tick_p50_ms", 0.0)), float(sys_m.get("tick_p99_ms", 0.0))])
        ax.bar(labels, vals, color="#9467bd")
        ax.axhline(100.0, color="#d62728", linestyle="--", label="Bio-Freeze Budget (100 ms)")
        ax.set_ylabel("Latency (ms)")
        ax.set_title(f"System Dual-Process Latency (RSS={sys_m.get('rss_end_mb', 0.0)} MB)")
        ax.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/system_pnc_integration/fig_system_latency_budget")))

    return created


if __name__ == "__main__":
    outs = generate_all_verified_plots()
    print(json.dumps({"generated_count": len(outs), "files": outs}, indent=2))
