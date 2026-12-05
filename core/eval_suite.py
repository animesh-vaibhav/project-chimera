from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def compute_ece(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> Tuple[float, float, List[float], List[float], List[int]]:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    ece, mce = 0.0, 0.0
    bin_accs, bin_confs, bin_counts = [], [], []
    for idx, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        in_bin = (confidences >= lo) & (confidences <= hi) if idx == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(in_bin))
        bin_counts.append(cnt)
        if cnt > 0:
            acc_b = float(np.mean(accuracies[in_bin]))
            conf_b = float(np.mean(confidences[in_bin]))
            diff = abs(conf_b - acc_b)
            ece += diff * (cnt / len(labels))
            mce = max(mce, diff)
            bin_accs.append(acc_b)
            bin_confs.append(conf_b)
        else:
            bin_accs.append(0.0)
            bin_confs.append(0.0)
    return float(ece), float(mce), bin_accs, bin_confs, bin_counts


def compute_multiclass_brier(y_true: np.ndarray, y_probs: np.ndarray) -> float:
    n_samples, n_classes = y_probs.shape
    y_oh = np.zeros((n_samples, n_classes), dtype=np.float64)
    y_oh[np.arange(n_samples), y_true] = 1.0
    return float(np.mean(np.sum((y_probs - y_oh) ** 2, axis=1)))


def compute_specificity(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Tuple[float, float, List[float]]:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))
    total = cm.sum()
    specs, supports = [], []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specs.append(float(tn / denom) if denom > 0 else 0.0)
        supports.append(int(cm[c, :].sum()))
    macro = float(np.mean(specs))
    sup_arr = np.asarray(supports, dtype=np.float64)
    weighted = float(np.sum(np.asarray(specs) * sup_arr) / sup_arr.sum()) if sup_arr.sum() > 0 else 0.0
    return macro, weighted, specs


def compute_topk_accuracy(y_true: np.ndarray, y_probs: np.ndarray, k: int) -> float:
    n_classes = y_probs.shape[1]
    if n_classes <= k:
        return 1.0
    topk = np.argsort(y_probs, axis=1)[:, -k:]
    return float(np.mean(np.any(topk == y_true[:, None], axis=1)))


def evaluate_classification(
    y_true: Sequence[int],
    y_probs: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_probs_arr = np.asarray(y_probs, dtype=np.float64)
    y_probs_arr = np.clip(y_probs_arr, 1e-12, 1.0)
    y_probs_arr = y_probs_arr / np.sum(y_probs_arr, axis=1, keepdims=True)
    n_classes = y_probs_arr.shape[1]
    labels_all = np.arange(n_classes)
    y_pred = np.argmax(y_probs_arr, axis=1)

    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_all, average="macro", zero_division=0
    )
    p_mic, r_mic, f1_mic, _ = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_all, average="micro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_all, average="weighted", zero_division=0
    )
    pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(
        y_true_arr, y_pred, labels=labels_all, average=None, zero_division=0
    )
    spec_mac, spec_wt, pc_spec = compute_specificity(y_true_arr, y_pred, n_classes)

    ece10, mce10, _, _, _ = compute_ece(y_probs_arr, y_true_arr, n_bins=10)
    ece15, mce15, _, _, _ = compute_ece(y_probs_arr, y_true_arr, n_bins=15)
    brier = compute_multiclass_brier(y_true_arr, y_probs_arr)
    nll = float(log_loss(y_true_arr, y_probs_arr, labels=labels_all))

    try:
        if n_classes == 2:
            roc_auc = float(roc_auc_score(y_true_arr, y_probs_arr[:, 1]))
            pr_auc = float(average_precision_score(y_true_arr, y_probs_arr[:, 1]))
        else:
            roc_auc = float(roc_auc_score(y_true_arr, y_probs_arr, multi_class="ovr", average="macro", labels=labels_all))
            y_oh = np.eye(n_classes)[y_true_arr]
            present = y_oh.sum(axis=0) > 0
            pr_auc = float(average_precision_score(y_oh[:, present], y_probs_arr[:, present], average="macro"))
    except Exception:
        roc_auc, pr_auc = float("nan"), float("nan")

    names = class_names if class_names and len(class_names) == n_classes else [str(i) for i in range(n_classes)]
    per_class = {
        names[i]: {
            "precision": float(pc_p[i]),
            "recall": float(pc_r[i]),
            "specificity": float(pc_spec[i]),
            "f1": float(pc_f1[i]),
            "support": int(pc_sup[i]),
        }
        for i in range(n_classes)
    }

    return {
        "n_samples": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
        "top1_accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "top3_accuracy": compute_topk_accuracy(y_true_arr, y_probs_arr, 3),
        "top5_accuracy": compute_topk_accuracy(y_true_arr, y_probs_arr, 5),
        "precision_macro": float(p_mac),
        "recall_macro": float(r_mac),
        "specificity_macro": float(spec_mac),
        "f1_macro": float(f1_mac),
        "precision_micro": float(p_mic),
        "recall_micro": float(r_mic),
        "f1_micro": float(f1_mic),
        "precision_weighted": float(p_wt),
        "recall_weighted": float(r_wt),
        "specificity_weighted": float(spec_wt),
        "f1_weighted": float(f1_wt),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred)),
        "cohens_kappa": float(cohen_kappa_score(y_true_arr, y_pred)),
        "roc_auc_ovr_macro": roc_auc,
        "pr_auc_macro": pr_auc,
        "ece_10bin": ece10,
        "mce_10bin": mce10,
        "ece_15bin": ece15,
        "mce_15bin": mce15,
        "brier_score": brier,
        "nll": nll,
        "per_class": per_class,
    }


def evaluate_splits(
    splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_json: Optional[pathlib.Path] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {"splits": {}}
    for split_name, (y_true, y_probs) in splits.items():
        results["splits"][split_name] = evaluate_classification(y_true, y_probs, class_names=class_names)

    if "train" in results["splits"] and "test" in results["splits"]:
        gap = results["splits"]["train"]["f1_macro"] - results["splits"]["test"]["f1_macro"]
        results["generalization_gap_f1"] = float(gap)
        results["overfit_flag_gt_5pct"] = bool(gap > 0.05)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def evaluate_biometrics(
    genuine_distances: Sequence[float],
    impostor_distances: Sequence[float],
    silence_control_acc: Optional[float] = None,
) -> Dict[str, Any]:
    gen = np.asarray(genuine_distances, dtype=np.float64)
    imp = np.asarray(impostor_distances, dtype=np.float64)
    y_true = np.concatenate([np.ones(len(gen)), np.zeros(len(imp))])
    scores = -np.concatenate([gen, imp])  # Higher score = more genuine

    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_dist_threshold = float(-thresholds[eer_idx])

    far_at_1pct_frr = float(np.interp(0.01, fnr[::-1], fpr[::-1]))
    frr_at_1pct_far = float(np.interp(0.01, fpr, fnr))
    min_dcf = float(np.min(0.5 * fnr + 0.5 * fpr))
    d_prime = float(abs(np.mean(imp) - np.mean(gen)) / np.sqrt(0.5 * (np.var(imp) + np.var(gen)) + 1e-12))

    out: Dict[str, Any] = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "eer": eer,
        "eer_distance_threshold": eer_dist_threshold,
        "far_at_1pct_frr": far_at_1pct_frr,
        "frr_at_1pct_far": frr_at_1pct_far,
        "min_dcf": min_dcf,
        "d_prime": d_prime,
    }
    if silence_control_acc is not None:
        out["silence_control_accuracy"] = float(silence_control_acc)
        out["silence_control_pass"] = bool(0.47 <= silence_control_acc <= 0.53)
    return out


def compare_models_significance(
    scores_model: Sequence[float],
    scores_baseline: Sequence[float],
    y_true: Optional[np.ndarray] = None,
    pred_model: Optional[np.ndarray] = None,
    pred_baseline: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(scores_model, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    boot_means = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(n_boot)]
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    wilcoxon_p = float("nan")
    if len(diff) >= 5 and np.any(diff != 0):
        _, wilcoxon_p = stats.wilcoxon(a, b)
        wilcoxon_p = float(wilcoxon_p)

    mcnemar_p = float("nan")
    if y_true is not None and pred_model is not None and pred_baseline is not None:
        c_m = np.asarray(pred_model) == np.asarray(y_true)
        c_b = np.asarray(pred_baseline) == np.asarray(y_true)
        n01 = int(np.sum((~c_m) & c_b))
        n10 = int(np.sum(c_m & (~c_b)))
        if n01 + n10 > 0:
            mcnemar_p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)

    return {
        "model_mean": float(np.mean(a)),
        "model_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "baseline_mean": float(np.mean(b)),
        "baseline_sd": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "delta_mean": float(np.mean(diff)),
        "bootstrap_95ci": [float(ci_lo), float(ci_hi)],
        "wilcoxon_p": wilcoxon_p,
        "mcnemar_p": mcnemar_p,
        "significant_p_lt_0_05": bool((not np.isnan(wilcoxon_p) and wilcoxon_p < 0.05) or (not np.isnan(mcnemar_p) and mcnemar_p < 0.05)),
    }


def _save_fig(fig: plt.Figure, out_base: pathlib.Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], out_base: pathlib.Path, title: str
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.array([[f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})" for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.7), max(5, len(class_names) * 0.6)))
    sns.heatmap(cm_norm * 100.0, annot=annot, fmt="", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax, cbar_kws={"label": "Row-Normalized %"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    _save_fig(fig, out_base)


def plot_reliability_diagram(y_true: np.ndarray, y_probs: np.ndarray, out_base: pathlib.Path, title: str, n_bins: int = 10) -> None:
    ece, mce, accs, confs, _ = compute_ece(y_probs, y_true, n_bins=n_bins)
    centers = np.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)
    width = 0.85 / n_bins
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    ax.bar(centers, accs, width=width, color="#2563eb", alpha=0.8, edgecolor="black", label="Empirical Accuracy")
    ax.bar(centers, np.abs(np.array(confs) - np.array(accs)), bottom=np.minimum(accs, confs), width=width, color="#ef4444", alpha=0.35, edgecolor="#b91c1c", hatch="//", label=f"ECE Gap ({ece:.4f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence max(p)")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(f"{title} (ECE={ece:.4f}, MCE={mce:.4f})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    _save_fig(fig, out_base)


def plot_jittered_boxplot(data_dict: Dict[str, Sequence[float]], out_base: pathlib.Path, title: str, ylabel: str) -> None:
    labels = list(data_dict.keys())
    values = [np.asarray(v, dtype=np.float64) for v in data_dict.values()]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.4), 5))
    ax.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True, boxprops={"facecolor": "#dbeafe", "edgecolor": "#1d4ed8"})
    rng = np.random.default_rng(42)
    for idx, vals in enumerate(values, start=1):
        jitter = rng.normal(0.0, 0.06, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color="#1e3a8a", alpha=0.75, s=28, zorder=3)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, out_base)


def run_self_test() -> None:
    rng = np.random.default_rng(2026)
    n_classes = 5
    names = ["WALK", "STOP", "LEFT", "RIGHT", "FREEZE"]

    def make_split(n: int, strength: float) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        logits = rng.normal(0.0, 1.0, size=(n, n_classes))
        logits[np.arange(n), y] += strength
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return y, exp_l / np.sum(exp_l, axis=1, keepdims=True)

    y_tr, p_tr = make_split(300, 3.0)
    y_va, p_va = make_split(120, 2.7)
    y_te, p_te = make_split(150, 2.6)

    out_dir = pathlib.Path("experiments/phase0_hardware/eval_self_test")
    res = evaluate_splits(
        {"train": (y_tr, p_tr), "val": (y_va, p_va), "test": (y_te, p_te)},
        out_json=out_dir / "metrics_train_val_test.json",
        class_names=names,
    )
    bio = evaluate_biometrics(rng.normal(0.18, 0.04, 100), rng.normal(0.62, 0.08, 100), silence_control_acc=0.505)
    sig = compare_models_significance([0.91, 0.92, 0.90, 0.93, 0.91], [0.84, 0.85, 0.83, 0.86, 0.85], y_te, np.argmax(p_te, 1), rng.integers(0, n_classes, len(y_te)))

    plot_confusion_matrix(y_te, np.argmax(p_te, axis=1), names, out_dir / "self_test_cm", "Self-Test Confusion Matrix")
    plot_reliability_diagram(y_te, p_te, out_dir / "self_test_ece", "Self-Test Reliability")
    plot_jittered_boxplot({"CoAtNet-0": [0.91, 0.92, 0.90, 0.93, 0.91], "ResNet-18": [0.84, 0.85, 0.83, 0.86, 0.85]}, out_dir / "self_test_box", "Self-Test 5-Seed Boxplot", "Macro-F1")

    assert res["splits"]["test"]["f1_macro"] > 0.70
    assert bio["silence_control_pass"] is True
    assert sig["significant_p_lt_0_05"] is True
    assert (out_dir / "self_test_cm.png").exists() and (out_dir / "self_test_cm.svg").exists()
    print(f"EVAL_SUITE_SELF_TEST_PASS | Test F1: {res['splits']['test']['f1_macro']:.4f} | GenGap: {res['generalization_gap_f1']:.4f} | EER: {bio['eer']:.4f} | p_mcnemar: {sig['mcnemar_p']:.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()