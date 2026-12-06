from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bricks.brick1_acoustic_key_id.collector import CANONICAL_37_KEYS
from bricks.brick1_acoustic_key_id.pack_shards import audit_brick1_provenance, pack_clean_v2_shards


def discover_sessions(slices_dir: pathlib.Path, aligned_only: bool = True) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    for fp in sorted(slices_dir.glob("keystroke_*.npz")):
        with np.load(fp, allow_pickle=False) as d:
            if "session_id" not in d or "audio" not in d or "label" not in d:
                continue
            sid = str(d["session_id"])
            lbl = str(d["label"])
            if lbl not in CANONICAL_37_KEYS:
                continue
            audio = d["audio"]
            peak_amp = float(np.max(np.abs(audio)))
            peak_idx = int(np.argmax(np.sum(audio.astype(np.float64) ** 2, axis=1)))
            is_aligned = (1240 <= peak_idx <= 1640) and (peak_amp >= 0.02)
            row = stats.setdefault(sid, {"total": 0, "aligned": 0})
            row["total"] += 1
            if is_aligned:
                row["aligned"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Non-destructively pack newly collected Brick 1 sessions into a versioned shard folder."
    )
    parser.add_argument("--slices-dir", default="data/brick1_audio/slices")
    parser.add_argument("--out-dir", default="data/shards/brick1_keystrokes_v3_upgraded")
    parser.add_argument("--new-only", action="store_true", help="Exclude session_1..3 and pack only session_4+ recordings.")
    parser.add_argument("--include-legacy-aligned", action="store_true", help="Include aligned samples from all sessions.")
    parser.add_argument("--val-session", default="session_5")
    parser.add_argument("--test-session", default="session_6")
    parser.add_argument("--feature-key", default="stft", choices=["stft", "mel", "cqt"])
    args = parser.parse_args()

    slices_dir = pathlib.Path(args.slices_dir)
    prov = audit_brick1_provenance(slices_dir=slices_dir)
    sess_stats = discover_sessions(slices_dir)
    all_sessions = sorted(sess_stats.keys())
    new_sessions = [s for s in all_sessions if s not in {"session_1", "session_2", "session_3"}]

    if args.new_only and not new_sessions:
        print(json.dumps({
            "status": "WAITING_FOR_MANUAL_COLLECTION",
            "message": "No session_4+ recordings found yet. Run collector.py with --session-id session_4..6 first.",
            "existing_session_stats": sess_stats,
            "provenance": prov,
        }, indent=2))
        return

    chosen_sessions: List[str] = new_sessions if args.new_only or (new_sessions and not args.include_legacy_aligned) else all_sessions
    if len(chosen_sessions) >= 3:
        val_sess = args.val_session if args.val_session in chosen_sessions else chosen_sessions[-2]
        test_sess = args.test_session if args.test_session in chosen_sessions else chosen_sessions[-1]
        train_sess = [s for s in chosen_sessions if s not in {val_sess, test_sess}]
    elif len(chosen_sessions) == 2:
        train_sess, val_sess, test_sess = [chosen_sessions[0]], chosen_sessions[1], chosen_sessions[1]
    else:
        train_sess, val_sess, test_sess = chosen_sessions, "session_2", "session_3"

    rep = pack_clean_v2_shards(
        slices_dir=slices_dir,
        out_shards_dir=pathlib.Path(args.out_dir),
        feature_key=args.feature_key,
        aligned_only=True,
        train_sessions=train_sess,
        val_sessions=[val_sess],
        test_sessions=[test_sess],
    )
    print(json.dumps({
        "status": "PACKED",
        "out_dir": args.out_dir,
        "sessions_used": chosen_sessions,
        "split_assignment": {"train": train_sess, "val": val_sess, "test": test_sess},
        "session_alignment_stats": sess_stats,
        "shard_report": rep,
    }, indent=2))


if __name__ == "__main__":
    main()
