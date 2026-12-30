"""Untrained Delivery render/scan/metrics integration test. No optimizer."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from protocol import (W, A, REPO, METRICS, SCENES, read, write, require, sha,
                      seed_all, geometry)


def main():
    import torch
    import argparse
    from scene import Scene, GaussianModel
    from arguments import ModelParams

    output = Path(sys.argv[1]).resolve()
    s = SCENES[0]
    geometry()
    seed_all(0)
    parent = Path("/dev/shm")
    if shutil.disk_usage(parent).free < 8 * 1024**3:
        parent = W / "tmp"
    ref = A / "ags" / s / "seed0"
    with tempfile.TemporaryDirectory(dir=parent, prefix="check2d_") as tmp:
        p = Path(tmp)
        parser = argparse.ArgumentParser()
        mp = ModelParams(parser)
        args = parser.parse_args(["-s", str(W / "input" / s), "-m", tmp, "--eval", "-r", "1"])
        ck = p / "initial.ply"
        with torch.no_grad():
            pc = GaussianModel(3)
            Scene(mp.extract(args), pc, shuffle=False)
            pc.save_ply(str(ck))
        subprocess.run([sys.executable, W / "kit/protocol.py", "render", s, p, ck], check=True)
        scan = read(ref / "scan.argv.json")
        scan[2] = str(p / "export/surface_samples.ply")
        with (output / "diagnostic_scan.log").open("w") as log:
            subprocess.run(scan, stdout=log, stderr=subprocess.STDOUT, check=True)
        tp = read(ref / "metrics.argv.json")[0]
        subprocess.run([tp, METRICS, "-m", p / "rgb", "--split", "test"], cwd=REPO, check=True)
        from run import validate
        result = validate(p, s, output / "diagnostic_scan.log", ck)
        require(result["views"] == 44, "camera count")
        write(output / "diagnostic.json", dict(mode="untrained-integration-only",
              views=result["views"], tests=6, thresholds=len(result["rows"]),
              surface_sha=result["surface"], initial_sha=sha(ck)))
        print("UNTRAINED_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
