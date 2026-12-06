from __future__ import annotations

import argparse
import json
import pathlib
import zipfile
from typing import Dict, List


def build_kaggle_private_bundle(
    out_dir: pathlib.Path = pathlib.Path("_chimera_kaggle_bundles"),
    shards_dir: pathlib.Path | None = None,
    include_external: bool = True,
) -> Dict[str, object]:
    """Package private Brick 1 shards, silence control files, and offline assets for Kaggle private upload."""
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_dir = pathlib.Path("data/shards/brick1_keystrokes_v3_upgraded")
    v2_al_dir = pathlib.Path("data/shards/brick1_keystrokes_v2_aligned")
    chosen_shards = shards_dir or (v3_dir if v3_dir.exists() else v2_al_dir)

    b1_zip = out_dir / "chimera_private_brick1_shards.zip"
    packed_files: List[str] = []
    with zipfile.ZipFile(b1_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if chosen_shards.exists():
            for fp in sorted(chosen_shards.rglob("*")):
                if fp.is_file():
                    arc = f"brick1_shards/{fp.name}"
                    zf.write(fp, arcname=arc)
                    packed_files.append(arc)
        manual_dir = pathlib.Path("data/brick1_audio/slices_v3_manual")
        if manual_dir.exists():
            for fp in sorted(manual_dir.glob("silence_*.npz")) + sorted(manual_dir.glob("desk_tap_*.npz")):
                arc = f"brick1_manual_controls/{fp.name}"
                zf.write(fp, arcname=arc)
                packed_files.append(arc)

    ext_zip = out_dir / "chimera_external_benchmarks.zip"
    ext_files: List[str] = []
    if include_external:
        with zipfile.ZipFile(ext_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder, prefix in [
                (pathlib.Path("data/external/cmu_dsl"), "cmu_dsl"),
                (pathlib.Path("data/external/kad_1.0"), "kad_1.0"),
                (pathlib.Path("assets/connectome"), "connectome"),
                (pathlib.Path("assets"), "assets_root"),
            ]:
                if folder.exists():
                    for fp in sorted(folder.rglob("*")):
                        if fp.is_file() and fp.suffix.lower() not in (".part", ".done"):
                            if prefix == "assets_root" and fp.parent != folder:
                                continue
                            arc = f"{prefix}/{fp.relative_to(folder).as_posix()}"
                            zf.write(fp, arcname=arc)
                            ext_files.append(arc)

    meta = {
        "title": "Project CHIMERA Private Brick 1 & Assets",
        "id": "animeshvaibhav/project-chimera-private-brick1",
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "brick1_shards_used": str(chosen_shards),
        "private_bundle_zip": str(b1_zip),
        "private_bundle_bytes": b1_zip.stat().st_size if b1_zip.exists() else 0,
        "private_file_count": len(packed_files),
        "external_bundle_zip": str(ext_zip) if include_external else None,
        "external_bundle_bytes": ext_zip.stat().st_size if (include_external and ext_zip.exists()) else 0,
        "external_file_count": len(ext_files),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare private Kaggle upload bundle (zero public leakage).")
    parser.add_argument("--shards-dir", default=None)
    parser.add_argument("--no-external", action="store_true")
    args = parser.parse_args()
    res = build_kaggle_private_bundle(
        shards_dir=pathlib.Path(args.shards_dir) if args.shards_dir else None,
        include_external=(not args.no_external),
    )
    print(json.dumps(res, indent=2))
