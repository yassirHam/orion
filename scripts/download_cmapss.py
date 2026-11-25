"""Download NASA C-MAPSS turbofan degradation data (O5.1, time series / RUL).

Source: Saxena, Goebel, Simon & Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation", PHM 2008 - NASA Prognostics
Center of Excellence data repository (public domain, US Government work).

The NASA portal timed out during this work, so the unmodified original files
are fetched from two Hugging Face mirrors pinned to commits and **verified
against the SHA-256 digests below** (recorded on 2026-10-30; the RUL_FD001
file was confirmed byte-identical across both mirrors, and every size matches
the original archive). A file is accepted only if its digest matches, so a
mirror cannot silently change the data.

Usage:
    python -m scripts.download_cmapss --subsets FD001 FD002 FD003 FD004
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

MIRRORS = [
    "https://huggingface.co/datasets/ZephyrNTempest/C-MAPSS/resolve/9b52074c9dd5528589a4a31030c0cf1269073551/data/CMAPSSData/{name}",
    "https://huggingface.co/datasets/gabrieleformis/cmapss-dataset/resolve/f956254d83df8cab349f65019b8db14d56213a0f/{name}",
]
SHA256 = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, dest: Path) -> str:
    if dest.exists() and sha256(dest) == SHA256[name]:
        return "cached"
    errors = []
    for template in MIRRORS:
        url = template.format(name=name)
        try:
            with urllib.request.urlopen(url, timeout=600) as r:  # noqa: S310 - pinned https mirrors
                dest.write_bytes(r.read())
        except OSError as exc:
            errors.append(f"{url}: {exc}")
            continue
        if sha256(dest) == SHA256[name]:
            return url.split("/datasets/")[1].split("/")[0] + "/" + url.split("/datasets/")[1].split("/")[1]
        errors.append(f"{url}: digest mismatch")
        dest.unlink()
    raise SystemExit(f"[cmapss] could not fetch a verified copy of {name}:\n  " + "\n  ".join(errors))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    args = ap.parse_args()
    target = Path(args.data_root) / "cmapss"
    target.mkdir(parents=True, exist_ok=True)
    for s in args.subsets:
        for kind in ("train", "test", "RUL"):
            name = f"{kind}_{s}.txt"
            src = fetch(name, target / name)
            print(f"[cmapss] {name:16s} sha256 ok ({src})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
