from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import numpy as np
import pandas as pd


def build_flywire_subconnectome_parquet(
    flywire_dir: pathlib.Path = pathlib.Path("data/external/flywire_v783"),
    out_parquet: pathlib.Path = pathlib.Path("assets/connectome/Connectivity_783.parquet"),
    min_syn_count: int = 6,
) -> Dict[str, object]:
    """Extract a 2,400-neuron biological subgraph from FlyWire FAFB v783 split cleanly by hemisphere."""
    nodes = pd.read_parquet(flywire_dir / "nodes.parquet")
    conns = pd.read_parquet(flywire_dir / "connections.parquet")

    out_deg = conns.groupby("pre")["syn_count"].sum()
    in_deg = conns.groupby("post")["syn_count"].sum()
    deg = out_deg.add(in_deg, fill_value=0.0)
    nodes["total_syn"] = nodes["root_id"].map(deg).fillna(0.0)

    picked_ids: List[int] = []
    used = set()

    def _pick_bilateral(mask: pd.Series, total_count: int) -> tuple[List[int], List[int]]:
        half = total_count // 2
        left_sub = (
            nodes[mask & nodes["side"].eq("left") & (~nodes["root_id"].isin(used))]
            .sort_values("total_syn", ascending=False)
            .head(half)
        )
        l_ids = left_sub["root_id"].astype(np.int64).tolist()
        used.update(l_ids)
        right_sub = (
            nodes[mask & nodes["side"].eq("right") & (~nodes["root_id"].isin(used))]
            .sort_values("total_syn", ascending=False)
            .head(total_count - len(l_ids))
        )
        r_ids = right_sub["root_id"].astype(np.int64).tolist()
        used.update(r_ids)
        # Fill any shortfall from remaining matching neurons
        rem = total_count - len(l_ids) - len(r_ids)
        if rem > 0:
            extra = (
                nodes[mask & (~nodes["root_id"].isin(used))]
                .sort_values("total_syn", ascending=False)
                .head(rem)["root_id"]
                .astype(np.int64)
                .tolist()
            )
            used.update(extra)
            r_ids.extend(extra)
        return l_ids, r_ids

    # Sensory (400): 200 left-side (0..199), 200 right-side (200..399) prioritizing auditory/mech/olfactory
    s_mask = nodes["cell_sub_class"].eq("auditory") | nodes["cell_class"].isin(["mechanosensory", "olfactory"])
    l_sens, r_sens = _pick_bilateral(s_mask, 400)
    picked_ids.extend(l_sens)
    picked_ids.extend(r_sens)

    # Kenyon Cells (1400): 700 left (400..1099), 700 right (1100..1799)
    l_kc, r_kc = _pick_bilateral(nodes["cell_class"].eq("Kenyon_Cell"), 1400)
    picked_ids.extend(l_kc)
    picked_ids.extend(r_kc)

    # MBON+MBIN (100): 50 left (1800..1849), 50 right (1850..1899)
    l_mb, r_mb = _pick_bilateral(nodes["cell_class"].isin(["MBON", "MBIN"]), 100)
    picked_ids.extend(l_mb)
    picked_ids.extend(r_mb)

    # Central Complex (300): 150 left (1900..2049), 150 right (2050..2199)
    l_cx, r_cx = _pick_bilateral(nodes["cell_class"].eq("CX"), 300)
    picked_ids.extend(l_cx)
    picked_ids.extend(r_cx)

    # Descending Neurons (200): 100 left (2200..2299), 100 right (2300..2399)
    l_dn, r_dn = _pick_bilateral(nodes["super_class"].eq("descending"), 200)
    picked_ids.extend(l_dn)
    picked_ids.extend(r_dn)

    p_aud = int(nodes[nodes["root_id"].isin(l_sens + r_sens)]["cell_sub_class"].eq("auditory").sum())
    p_mech = int(nodes[nodes["root_id"].isin(l_sens + r_sens)]["cell_class"].eq("mechanosensory").sum())
    p_olf = int(nodes[nodes["root_id"].isin(l_sens + r_sens)]["cell_class"].eq("olfactory").sum())
    p_kc, p_mb, p_cx, p_dn = l_kc + r_kc, l_mb + r_mb, l_cx + r_cx, l_dn + r_dn

    assert len(picked_ids) == 2400, f"Expected 2400 picked neurons, got {len(picked_ids)}"
    id_to_idx = {rid: idx for idx, rid in enumerate(picked_ids)}

    sub_conns = conns[
        conns["pre"].isin(id_to_idx)
        & conns["post"].isin(id_to_idx)
        & (conns["syn_count"] >= min_syn_count)
    ].copy()

    sub_conns["pre_idx"] = sub_conns["pre"].map(id_to_idx).astype(np.int64)
    sub_conns["post_idx"] = sub_conns["post"].map(id_to_idx).astype(np.int64)
    # Sign edges using FlyWire neurotransmitter prediction columns (Dale's law: ACh excitatory, GABA/Glut inhibitory)
    exc_prob = sub_conns["ach"].to_numpy(dtype=np.float32)
    inh_prob = sub_conns["gaba"].to_numpy(dtype=np.float32) + sub_conns["glut"].to_numpy(dtype=np.float32)
    nt_sign = np.where(exc_prob >= inh_prob, 1.0, -1.0).astype(np.float32)
    mag = np.clip(0.08 * np.log1p(sub_conns["syn_count"].to_numpy(dtype=np.float32)), 0.05, 0.50)

    out_df = pd.DataFrame({
        "pre": sub_conns["pre_idx"],
        "post": sub_conns["post_idx"],
        "weight": (nt_sign * mag).astype(np.float32),
        "syn_count": sub_conns["syn_count"].astype(np.int32),
        "nt_sign": nt_sign,
    })

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)

    summary = {
        "source": "SLOP011/flywire-fafb-connectome (v783)",
        "out_parquet": str(out_parquet),
        "n_neurons": 2400,
        "n_edges": int(len(out_df)),
        "min_syn_count": min_syn_count,
        "partitions": {
            "sensory": {"range": [0, 400], "auditory": p_aud, "mechanosensory": p_mech, "olfactory": p_olf},
            "kenyon_cells": {"range": [400, 1800], "count": len(p_kc)},
            "mbon_mbin": {"range": [1800, 1900], "count": len(p_mb)},
            "central_complex": {"range": [1900, 2200], "count": len(p_cx)},
            "descending": {"range": [2200, 2400], "count": len(p_dn)},
        },
        "excitatory_edges": int(np.sum(nt_sign > 0)),
        "inhibitory_edges": int(np.sum(nt_sign < 0)),
    }
    (out_parquet.parent / "subconnectome_783_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_flywire_subconnectome_parquet(), indent=2))
