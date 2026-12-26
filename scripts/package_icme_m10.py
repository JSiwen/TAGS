"""Build the M10 Linux kit from the current paper's frozen M8 comparisons."""

import csv
import hashlib
import json
import tarfile
from pathlib import Path

scripts = Path(__file__).resolve().parent
draft = scripts.parent / "output/icme2027_first_draft"
kit = draft / "M10"
kit.mkdir(exist_ok=True)
files = ["icme_m10.py", "icme_m10.bash", "icme_m8_scan.py", "icme_m8_rgb.py"]
for f in files:
    (kit / f).write_bytes((scripts / f).read_bytes().replace(b"\r\n", b"\n"))
plan = "ICME_plan_20261218.json"
raw = (draft / plan).read_bytes()
if (
    hashlib.sha256(raw).hexdigest()
    != "c273b347b14bdb5483af60a1ae7d0c9d7d5b37664537b69339ee30205938695f"
):
    raise ValueError("Unexpected frozen plan")
(kit / plan).write_bytes(raw)
with (draft / "M8_geometry/paired.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
fixed = {}
for scene in ["delivery", "playground", "courtyard"]:
    fixed[scene] = []
    for i in range(3):
        (row,) = [
            r
            for r in rows
            if r["scene"] == scene and int(r["seed"]) == i and r["scope"] == "paired"
        ]
        fixed[scene].append(
            {
                k: float(row["Fixed_" + k])
                for k in ("A", "C", "F1", "PSNR", "SSIM", "LPIPS")
            }
        )
(kit / "fixed.json").write_bytes(json.dumps(fixed, indent=2).encode())
files.extend([plan, "fixed.json"])
(kit / "SHA256SUMS").write_bytes(
    "".join(
        hashlib.sha256((kit / f).read_bytes()).hexdigest() + "  " + f + "\n"
        for f in files
    ).encode()
)
with tarfile.open(draft / "ICME_M10_tools.tar.gz", "w:gz") as t:
    for f in [*files, "SHA256SUMS"]:
        t.add(kit / f, arcname=f)
