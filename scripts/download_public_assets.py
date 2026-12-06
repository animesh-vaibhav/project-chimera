from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from typing import Dict


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: pathlib.Path, timeout: int = 120) -> Dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[CACHED] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "cached": True}

    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[DOWNLOAD] {dest.name} <- {url}", flush=True)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl:
        cmd = [
            curl,
            "-fL",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--speed-time",
            "30",
            "--speed-limit",
            "2048",
            "-C",
            "-",
            "-o",
            str(tmp),
            url,
        ]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            print(f"[DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
            return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "cached": False}
        err_msg = (res.stderr or "").strip()
        raise RuntimeError(f"curl failed ({res.returncode}) for {url}: {err_msg}")

    req = urllib.request.Request(url, headers={"User-Agent": "Project-CHIMERA-Verifier/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        total = 0
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            total += len(buf)
            if total % (10 * 1024 * 1024) < len(buf):
                print(f"  ... {dest.name}: {total / 1e6:.1f} MB", flush=True)
    tmp.replace(dest)
    print(f"[DONE] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest), "cached": False}


def extract_archive(archive_path: pathlib.Path, out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".extracted_{archive_path.name}.done"
    if marker.exists():
        return sum(1 for p in out_dir.rglob("*") if p.is_file() and not p.name.startswith(".extracted_"))
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(out_dir)
    elif archive_path.suffix.lower() in (".tar", ".gz", ".tgz"):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(out_dir, filter="data")
    marker.write_text("ok", encoding="utf-8")
    cnt = sum(1 for p in out_dir.rglob("*") if p.is_file() and not p.name.startswith(".extracted_"))
    print(f"[EXTRACTED] {archive_path.name} -> {out_dir} ({cnt} files)", flush=True)
    return cnt


def run_downloads() -> Dict[str, object]:
    results: Dict[str, object] = {}

    # 1. Laya typed-decisions weights (~846 MB cached via laya / HF)
    try:
        print("[DOWNLOAD] Laya typed-decisions weights via laya.LayaRouter ...", flush=True)
        import laya
        criteria = {
            "WALK": "Move forward cleanly across the arena",
            "IDLE": "Stay stationary and await further input",
            "LEFT": "Turn left",
            "RIGHT": "Turn right",
        }
        router = laya.LayaRouter(criteria=criteria, model="typed-decisions")
        choice = router.invoke("Robot command walk forward")
        ans = (router.last_decision or {}).get("answers", {}).get("route", {})
        results["EXT-10_laya_typed_decisions"] = {
            "status": "OK",
            "model": "typed-decisions",
            "probe_choice": str(choice),
            "probe_confidence": float(ans.get("answer_confidence", ans.get("confidence", 0.0))),
        }
        print(f"[DONE] Laya probe -> {results['EXT-10_laya_typed_decisions']}", flush=True)
    except Exception as exc:
        results["EXT-10_laya_typed_decisions"] = {"status": "ERROR", "error": repr(exc)}

    # 2. FlyWire FAFB Connectome v783 Parquet (SLOP011/flywire-fafb-connectome, ~477 MB)
    try:
        print("[DOWNLOAD] FlyWire v783 SLOP011/flywire-fafb-connectome ...", flush=True)
        from huggingface_hub import hf_hub_download
        fw_dir = pathlib.Path("data/external/flywire_v783")
        fw_dir.mkdir(parents=True, exist_ok=True)
        fw_res: Dict[str, object] = {"status": "OK"}
        for fname in ["meta.json", "README.md", "nodes.parquet", "connections.parquet"]:
            local_p = pathlib.Path(
                hf_hub_download(repo_id="SLOP011/flywire-fafb-connectome", filename=fname, repo_type="dataset", local_dir=str(fw_dir))
            )
            fw_res[fname] = {"path": str(local_p), "bytes": local_p.stat().st_size, "sha256": sha256_file(local_p)}
        results["EXT-11_flywire_v783"] = fw_res
        print("[DONE] FlyWire v783 downloaded and checksummed.", flush=True)
    except Exception as exc:
        results["EXT-11_flywire_v783"] = {"status": "ERROR", "error": repr(exc)}

    # 3. CMU DSL-StrongPasswordData (11.3 MB)
    try:
        cmu_path = pathlib.Path("data/external/cmu_dsl/DSL-StrongPasswordData.txt")
        results["EXT-02_cmu_dsl"] = download_url("https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.txt", cmu_path)
    except Exception as exc:
        results["EXT-02_cmu_dsl"] = {"status": "ERROR", "error": repr(exc)}

    # 4. KAD 1.0 (Zenodo 14809537, ~124 MB)
    try:
        kad_zip = pathlib.Path("data/external/archives/kad-1.0.zip")
        kad_meta = download_url("https://zenodo.org/api/records/14809537/files/spatam/kad-1.0.zip/content", kad_zip)
        kad_meta["extracted_files"] = extract_archive(kad_zip, pathlib.Path("data/external/kad_1.0"))
        results["EXT-01_kad_1_0"] = kad_meta
    except Exception as exc:
        results["EXT-01_kad_1_0"] = {"status": "ERROR", "error": repr(exc)}

    # 5. GRID Corpus Speaker s1 (video + audio + align, ~499 MB)
    try:
        grid_dir = pathlib.Path("data/external/grid_s1")
        g_vid_zip = pathlib.Path("data/external/archives/s1.mpg_vcd.zip")
        g_aud_tar = pathlib.Path("data/external/archives/s1_audio.tar")
        g_aln_tar = pathlib.Path("data/external/archives/s1_align.tar")
        g_vid = download_url("https://spandh.dcs.shef.ac.uk/gridcorpus/s1/video/s1.mpg_vcd.zip", g_vid_zip)
        g_vid["extracted_files"] = extract_archive(g_vid_zip, grid_dir / "video")
        g_aud = download_url("https://spandh.dcs.shef.ac.uk/gridcorpus/s1/audio/s1.tar", g_aud_tar)
        g_aud["extracted_files"] = extract_archive(g_aud_tar, grid_dir / "audio")
        g_aln = download_url("https://spandh.dcs.shef.ac.uk/gridcorpus/s1/align/s1.tar", g_aln_tar)
        g_aln["extracted_files"] = extract_archive(g_aln_tar, grid_dir / "align")
        results["EXT-04_grid_s1"] = {"video": g_vid, "audio": g_aud, "align": g_aln}
    except Exception as exc:
        results["EXT-04_grid_s1"] = {"status": "ERROR", "error": repr(exc)}

    # 6. DEMAND Acoustic Noise (OOFFICE 16k ~89 MB; OOFFICE 48k ~278 MB)
    demand_dir = pathlib.Path("data/external/demand")
    d_res: Dict[str, object] = {}
    for label, sub in [("16k", "OOFFICE_16k.zip"), ("48k", "OOFFICE_48k.zip")]:
        try:
            zpath = pathlib.Path(f"data/external/archives/{sub}")
            meta = download_url(f"https://zenodo.org/api/records/1227121/files/{sub}/content", zpath)
            meta["extracted_files"] = extract_archive(zpath, demand_dir / sub.replace(".zip", ""))
            d_res[label] = meta
        except Exception as exc:
            d_res[label] = {"status": "ERROR", "error": repr(exc)}
    results["EXT-03_demand_ooffice"] = d_res

    manifest_path = pathlib.Path("data/external/download_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_downloads()
    print(json.dumps(out, indent=2))
