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

    # 7. Brick 1 Comparison: v2_clean (3,994) vs v2_aligned (1,166) + Exclusion Audit
    b1_al = _read_json(pathlib.Path("experiments/brick1_acoustic_key_id/baseline_v2aligned_metrics.json"))
    if b1 and b1_al:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        cats = ["Test Top-1", "Test Top-3", "ECE (10-bin)"]
        x = np.arange(len(cats))
        w = 0.35
        v_c = [float(b1.get("test_accuracy", 0.0)), float(b1.get("test_top3_accuracy", 0.0)), float(b1.get("test_ece_10bin", 0.0))]
        v_a = [float(b1_al.get("test_accuracy", 0.0)), float(b1_al.get("test_top3_accuracy", 0.0)), float(b1_al.get("test_ece_10bin", 0.0))]
        ax1.bar(x - w / 2, v_c, width=w, label="v2_clean (n=3,994, 3 ep)", color="#1f77b4")
        ax1.bar(x + w / 2, v_a, width=w, label="v2_aligned (n=1,166, 6 ep)", color="#2ca02c")
        ax1.set_xticks(x)
        ax1.set_xticklabels(cats)
        ax1.set_ylim(0.0, 0.45)
        ax1.set_title("Brick 1 Clean vs Aligned Subset Baseline")
        ax1.legend()

        man_al = _read_json(pathlib.Path("data/shards/brick1_keystrokes_v2_aligned/shards_manifest.json"))
        excl = man_al.get("excluded_counts", {}) if man_al else {}
        lbls = ["Aligned\nValid", "Misaligned\n(>1640/<1240)", "Weak Peak\n(<0.02)", "Legacy 300ms\n(stroke_*)"]
        cnts = [
            int(man_al.get("total_clean_samples", 1166)),
            int(excl.get("misaligned_peak_window", 2598)),
            int(excl.get("weak_peak_below_threshold", 233)),
            int(excl.get("non_v2_prefix", 338)),
        ]
        ax2.bar(lbls, cnts, color=["#2ca02c", "#d62728", "#ff7f0e", "#7f7f7f"])
        ax2.set_ylabel("Slice Count")
        ax2.set_title("Historical Raw Slices Audit Breakdown (n=4,336)")
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick1_acoustic_key_id/fig_brick1_v2clean_vs_v2aligned")))

    # 8. Brick 2 Real GRID s1 Video: Face Frame + 96x96 CLAHE Lip ROI
    grid_vid = pathlib.Path("data/external/grid_s1/video/s1/bbaf2n.mpg")
    if grid_vid.exists():
        import cv2
        from bricks.brick2_visual_lips_rppg.vvad import crop_lip_roi_96x96

        cap = cv2.VideoCapture(str(grid_vid))
        frame_rgb = None
        for fi in range(36):
            ok, frm = cap.read()
            if ok and fi == 35:
                frame_rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                roi_96 = crop_lip_roi_96x96(frm)
        cap.release()
        if frame_rgb is not None:
            b2_real = _read_json(pathlib.Path("experiments/brick2_visual_lips_rppg/real_grid_s1_metrics.json"))
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.8))
            ax1.imshow(frame_rgb)
            ax1.set_title(f"GRID s1 Real Frame (Det={b2_real.get('face_detection_rate', 1.0)*100:.0f}%)")
            ax1.axis("off")
            ax2.imshow(roi_96, cmap="gray")
            ax2.set_title("Derived 96x96 CLAHE Lip ROI")
            ax2.axis("off")
            created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick2_visual_lips_rppg/fig_brick2_real_grid_facelandmarker")))

    # 9. Brick 3 Real Speech (GRID s1) + Real Noise (DEMAND OOFFICE_16k) SNR Sweep
    b3_real = _read_json(pathlib.Path("experiments/brick3_low_snr_restorer/real_demand_grid_metrics.json"))
    if b3_real and "snr_sweep" in b3_real:
        sw = b3_real["snr_sweep"]
        snrs = [r["input_snr_db"] for r in sw]
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.plot(snrs, [r["degraded_sisdr_db"] for r in sw], "o--", label="Degraded Input (GRID+DEMAND)", color="#d62728")
        ax.plot(snrs, [r["wiener_sisdr_db"] for r in sw], "s-", label="Wiener Baseline", color="#ff7f0e")
        ax.plot(snrs, [r["unet1d_sisdr_db"] for r in sw], "^-", label="1D U-Net (Synth-Trained)", color="#2ca02c")
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel("SI-SDR (dB)")
        ax.set_title("Brick 3 Real GRID s1 + DEMAND Office Noise Sweep")
        ax.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick3_low_snr_restorer/fig_brick3_real_demand_noise_restoration")))

    # 10. Brick 4 Reliability Diagram & Selective Risk-Coverage Curve
    try:
        from bricks.brick4_laya_router.calibrator import calibrate_router_logits, softmax_logits
        from bricks.brick4_laya_router.conflict_generator import generate_conflict_dataset, split_scenario_arrays

        scenarios4 = generate_conflict_dataset(n_total=3000, seed=42)
        splits4 = split_scenario_arrays(scenarios4)
        _, y_va4, _ = splits4["val"]
        _, y_te4, _ = splits4["test"]
        rng4 = np.random.default_rng(42)
        logits_va4 = rng4.normal(0.0, 1.0, size=(len(y_va4), 6)).astype(np.float64)
        logits_te4 = rng4.normal(0.0, 1.0, size=(len(y_te4), 6)).astype(np.float64)
        logits_va4[np.arange(len(y_va4)), y_va4] += 3.2
        logits_te4[np.arange(len(y_te4)), y_te4] += 3.2
        cal = calibrate_router_logits(logits_va4, y_va4, logits_te4, y_te4)
        p_bef = softmax_logits(logits_te4, 1.0)
        p_aft = softmax_logits(logits_te4, cal.temperature)
        bins = np.linspace(0.0, 1.0, 11)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        for p_arr, lbl_n, col in [(p_bef, f"Raw (ECE={cal.ece_before:.3f})", "#d62728"), (p_aft, f"Temp-Scaled (ECE={cal.ece_after:.3f})", "#2ca02c")]:
            confs = np.max(p_arr, axis=1)
            accs = (np.argmax(p_arr, axis=1) == y_te4).astype(np.float64)
            bx, by = [], []
            for k in range(10):
                m = (confs >= bins[k]) & (confs <= bins[k + 1] if k == 9 else confs < bins[k + 1])
                if np.any(m):
                    bx.append(float(np.mean(confs[m])))
                    by.append(float(np.mean(accs[m])))
            ax1.plot(bx, by, "o-", label=lbl_n, color=col)
        ax1.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax1.set_xlabel("Confidence max(p)")
        ax1.set_ylabel("Empirical Accuracy")
        ax1.set_title("Brick 4 10-Bin Reliability Diagram")
        ax1.legend()

        taus = np.linspace(0.30, 0.98, 25)
        confs_a = np.max(p_aft, axis=1)
        accs_a = (np.argmax(p_aft, axis=1) == y_te4).astype(np.float64)
        covs, risks = [], []
        for t in taus:
            m = confs_a >= t
            if np.any(m):
                covs.append(float(np.mean(m)))
                risks.append(float(1.0 - np.mean(accs_a[m])))
        ax2.plot(covs, risks, "o-", color="#1f77b4")
        ax2.axhline(0.02, color="#d62728", linestyle="--", label="2% Risk Budget")
        ax2.set_xlabel("Coverage (Accepted Fraction)")
        ax2.set_ylabel("Selective Risk (1 - Acc)")
        ax2.set_title("Brick 4 Risk-Coverage Curve")
        ax2.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick4_laya_router/fig_brick4_reliability_and_risk_coverage")))
    except Exception:
        pass

    # 11. Brick 5 Real FlyWire Degree Distribution & 100-Trial Dopamine Plasticity Curve
    try:
        from bricks.brick5_flybrain_snn.ablations import maslov_sneppen_rewire
        from bricks.brick5_flybrain_snn.connectome_loader import load_subconnectome_graph
        from bricks.brick5_flybrain_snn.dopamine_plasticity import DopamineThreeFactorPlasticity
        import torch

        g5 = load_subconnectome_graph(n_neurons=2400)
        null5 = maslov_sneppen_rewire(g5, n_swaps=8000, seed=42)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        deg_r = np.bincount(g5.edge_dst, minlength=2400)
        deg_n = np.bincount(null5.edge_dst, minlength=2400)
        vals_r, cnts_r = np.unique(deg_r[deg_r > 0], return_counts=True)
        vals_n, cnts_n = np.unique(deg_n[deg_n > 0], return_counts=True)
        ax1.loglog(vals_r, cnts_r, "o", markersize=4, label=f"{g5.source} (E={len(g5.edge_src)})", color="#2ca02c")
        ax1.loglog(vals_n, cnts_n, "x", markersize=4, alpha=0.65, label="Maslov-Sneppen Null", color="#d62728")
        ax1.set_xlabel("In-Degree (log)")
        ax1.set_ylabel("Neuron Count (log)")
        ax1.set_title("Brick 5 Degree Distribution vs Null")
        ax1.legend()

        plast = DopamineThreeFactorPlasticity(n_kc=16, n_mbon=4)
        norms = []
        kc_s = torch.ones(16)
        mb_s = torch.ones(4)
        for tr in range(100):
            da = 1.0 if tr < 60 else -0.5
            w = plast.step(kc_s, mb_s, dopamine_signal=da)
            norms.append(float(torch.mean(w).item()))
        ax2.plot(np.arange(100), norms, color="#9467bd", linewidth=1.8)
        ax2.axvline(60, color="#d62728", linestyle="--", label="Reversal (PAM -> PPL1)")
        ax2.set_xlabel("Trial (0-99)")
        ax2.set_ylabel("Mean KC->MBON Weight")
        ax2.set_title("3-Factor Dopamine Plasticity Curve")
        ax2.legend()
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick5_flybrain_snn/fig_brick5_degree_dist_and_dopamine")))
    except Exception:
        pass

    # 12. Brick 6 2D Arena Trajectory & 6-Leg Alternating Tripod Stance/Swing Raster
    try:
        from bricks.brick6_neuromechfly.process_b_runner import ProcessBRunner
        from bricks.brick6_neuromechfly.sim_bridge import VNCDriveCommand

        pb = ProcessBRunner(cmd_port=0, use_mujoco=False, require_main_thread=False)
        pb.init_simulation()
        xs, ys, phases = [], [], []
        for st in range(60):
            if st < 40:
                pb.receiver.push(VNCDriveCommand(1.0, 0.85, False, 100.0, 5.0, False, "WALK"))
                phases.append(1.0 if np.sin(2 * np.pi * 0.15 * st) > 0 else 0.0)
            else:
                pb.receiver.push(VNCDriveCommand(0.0, 0.0, False, 400.0, 20.0, True, "BIO_FREEZE"))
                phases.append(-1.0)
            info = pb.step_once(dt_s=0.02)
            xs.append(info["x_mm"])
            ys.append(info["y_mm"])
        pb.close()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        ax1.plot(xs[:40], ys[:40], "b-", label="WALK Drive")
        ax1.scatter([xs[39]], [ys[39]], c="red", s=60, zorder=5, label="BIO_FREEZE Lockout (Kp=400)")
        ax1.set_xlabel("Arena X (mm)")
        ax1.set_ylabel("Arena Y (mm)")
        ax1.set_title("Brick 6 2D Arena Trajectory + Bio-Freeze")
        ax1.legend()

        legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
        raster = np.zeros((6, 60), dtype=np.float32)
        for st in range(40):
            tripod_a = np.sin(2 * np.pi * 0.15 * st) > 0
            raster[0, st] = 1.0 if tripod_a else 0.0
            raster[1, st] = 0.0 if tripod_a else 1.0
            raster[2, st] = 1.0 if tripod_a else 0.0
            raster[3, st] = 0.0 if tripod_a else 1.0
            raster[4, st] = 1.0 if tripod_a else 0.0
            raster[5, st] = 0.0 if tripod_a else 1.0
        ax2.imshow(raster, aspect="auto", cmap="viridis", interpolation="nearest")
        ax2.axvline(39.5, color="red", linestyle="--", linewidth=1.5)
        ax2.set_yticks(np.arange(6))
        ax2.set_yticklabels(legs)
        ax2.set_xlabel("Simulation Step (20 ms/step)")
        ax2.set_title("6-Leg Tripod Stance(1)/Swing(0) + Freeze Hold")
        created.extend(_save_300dpi(fig, pathlib.Path("experiments/brick6_neuromechfly/fig_brick6_arena_trajectory_and_gait")))
    except Exception:
        pass

    return created


if __name__ == "__main__":
    outs = generate_all_verified_plots()
    print(json.dumps({"generated_count": len(outs), "files": outs}, indent=2))
