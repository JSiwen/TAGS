"""Seeded 2DGS stages. Only pilot and train explicitly enter train.py."""
import argparse
import csv
import math
import os
import re
import shlex
import shutil
import statistics as stats
import subprocess
import sys
import time
from pathlib import Path as P

from protocol import (W, A, REPO, GEOM, METRICS, PLAN, SCENES, read, write, sha,
                      require, geometry, prepare)

TOLS = [.01, .02, .05, .1, .2, .5]
FIXED = A / "kit/fixed.json"
SEEDS = (0, 1, 2)
FORMAL = [(s, i) for s in SCENES for i in SEEDS]
KEYS = ("A", "C", "F1", "PSNR", "SSIM", "LPIPS")


def validate(path, scene, scanlog, ck):
    from PIL import Image
    import numpy as np
    text = scanlog.read_text()
    columns = []
    for label in ("Tolerances", "Accuracies", "Completenesses", "F1-scores"):
        line, = re.findall("^" + label + r":\s*(.+)$", text, re.M)
        vals = list(map(float, line.split()))
        require(len(vals) == 6 and all(0 <= v <= 1 for v in vals), label)
        columns.append(vals)
    require(columns[0] == TOLS, "tolerances")
    rows = list(zip(*columns))
    for _, a, c, f in rows:
        require(abs(f - (2*a*c/(a+c) if a+c else 0)) < 1e-5, "F1")
    r = read(path / "render.json")
    base = A / "ags" / scene
    cameras = read(base / "split.json")
    export = path / "export"
    require(r["scene"] == scene and r["checkpoint"] == sha(ck), "checkpoint")
    require(r["surface"] == sha(export / "surface_samples.ply"), "surface")
    require(read(export / "summary.json")["status"] == "ok", "geometry failed")
    n = len(cameras["train"]) + len(cameras["test"])
    for name, count in (("per_view", n), ("per_pair", n*(n-1))):
        with (export / (name + ".csv")).open() as f:
            require(len(list(csv.DictReader(f))) == count, name)
    rgb = path / "rgb"
    total = read(rgb / "results.json")["ours_30000"]
    per = read(rgb / "per_view.json")["ours_30000"]
    names = {P(k).stem + ".png" for k in cameras["test"]}
    for key in KEYS[3:]:
        require(set(per[key]) == names and
                abs(stats.mean(per[key].values()) - total[key]) < 1e-5, key)
    for k in cameras["test"]:
        fn = P(k).stem + ".png"
        gt = np.array(Image.open(base / "input/images_4" / k).convert("RGB"))
        test = rgb / "test/ours_30000"
        require(np.array_equal(gt, np.array(Image.open(test / "gt" / fn))), fn)
        require(np.array(Image.open(test / "renders" / fn)).shape == gt.shape, fn)
    total.update(dict(zip(KEYS[:3], [v*100 for v in rows[1][1:]])))
    return dict(**total, rows=rows, views=n, surface=r["surface"], model=r["checkpoint"],
                primitives=r["primitives"])


def location(s, i, pilot=False):
    return W / ("pilot" if pilot else "formal") / s / f"seed{i}"


def command(s, i, pilot=False):
    steps = 7052 if pilot else 30000
    return [sys.executable, str(W/"official/train.py"), "-s", str(W/"input"/s),
            "-m", str(location(s, i, pilot)/"model"), "--eval", "-r", "1",
            "--iterations", str(steps), "--seed", str(i), "--depth_ratio", "0",
            "--lambda_normal", "0.05", "--lambda_dist", "10", "--test_iterations",
            "-1", "--save_iterations", str(steps)]


def launch(path, label, argv, cwd=W):
    cmd = list(map(str, argv))
    print(shlex.join(cmd), flush=True)
    write(path / (label + ".argv.json"), cmd)
    start = time.time()
    with (path / (label + ".log")).open("x") as log:
        proc = subprocess.run(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    write(path / (label + ".exit.json"), dict(exit=proc.returncode, start=start,
                                            seconds=time.time()-start))
    require(proc.returncode == 0, f"See {path}/{label}.log")


def snapshot():
    import torch
    import simple_knn._C
    import diff_surfel_rasterization._C
    files = [PLAN, FIXED, METRICS, GEOM, P(read(PLAN)["evaluator"]),
             P(simple_knn._C.__file__), P(diff_surfel_rasterization._C.__file__)]
    for folder in ("kit", "official", "surf/diff_surfel_rasterization"):
        files.extend((W/folder).rglob("*.py"))
    files.extend([W/"surf/cuda_rasterizer/forward.cu", W/"surf/rasterize_points.cu",
                  W/"kit/env.bash", W/"env/pyvenv.cfg"])
    for s in SCENES:
        base = A / "ags" / s
        files.extend([base/"split.json", base/"inputs.json", base/"seed0/scan.argv.json",
                      base/"seed0/export_manifest.json", base/"seed0/surface.json",
                      W/"input"/s/"cameras_native.json", W/"input"/s/"sparse/0/points3D.ply"])
    return dict(files={str(p): sha(p) for p in sorted(files)},
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                torch=str(torch.__version__), python=sys.version, interpreter=sys.executable,
                commands=[command(s, i) for s, i in FORMAL])


def precheck():
    import ast
    import tempfile
    import runpy
    # Parse actual upstream CLI with the main guard disabled. Never call training.
    mod = runpy.run_path(str(W/"official/train.py"), run_name="icme_args_only")
    tree = ast.parse((W/"official/train.py").read_text())
    guard, = [x for x in tree.body if isinstance(x, ast.If) and
              isinstance(x.test, ast.Compare) and isinstance(x.test.left, ast.Name)
              and x.test.left.id == "__name__"]
    prefix = []
    for node in guard.body:
        prefix.append(node)
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "args":
            break
    require(getattr(prefix[-1].targets[0], "id", "") == "args", "parser")
    parser = compile(ast.Module(body=prefix, type_ignores=[]), "upstream-cli", "exec")
    original = sys.argv
    try:
        for s, i, pilot in [(s, i, False) for s, i in FORMAL] + [("delivery", 0, True)]:
            sys.argv = command(s, i, pilot)[1:]
            exec(parser, mod)
            a = mod["args"]
            require((a.seed, a.resolution, a.eval, a.iterations, a.lambda_dist,
                     a.lambda_normal, a.depth_ratio, a.test_iterations) ==
                    (i, 1, True, 7052 if pilot else 30000, 10, .05, 0, [-1]), s)
    finally:
        sys.argv = original
    base = P(tempfile.mkdtemp(prefix="preflight_", dir=W))
    print("Checks in", base, flush=True)
    for s in SCENES:
        path = base/s
        path.mkdir()
        launch(path, "check", [sys.executable, W/"kit/protocol.py", "check", s, path])
        report = read(path/"preflight.json")
        require(report["valid_pixels"] > 0, s)
        print(s, report["native"], report["calibration"], report["valid_pixels"])
    obj = snapshot()
    for argv in obj["commands"]:
        print(shlex.join(argv))
    write(base/"verified.json", obj)
    write(W/"checked.json", obj)
    print("CHECK PASS", base, flush=True)


def checkpoint(path, pilot=False):
    it = 7052 if pilot else 30000
    return path/"model/point_cloud"/f"iteration_{it}"/"point_cloud.ply"


def verify_training(path, s, i, pilot=False):
    ck = checkpoint(path, pilot)
    require(read(path/"train.exit.json")["exit"] == 0 and ck.stat().st_size > 0, ck)
    require(read(path/"train.argv.json") == command(s, i, pilot), "training argv")
    require(read(path/"model/registered.json")["torch_seed"] == i, "seed")
    log = (path/"train.log").read_text(errors="replace")
    require("Training complete." in log and f"ICME_SEED {i} {i}" in log, "completion")
    effects = {}
    for row in re.findall(r"ICME_EFFECT (\d+) ([^\s]+) ([^\s]+) ([^\s]+) ([^\s]+) ([^\s]+)", log):
        step, *values = row
        numbers = list(map(float, values))
        require(all(map(math.isfinite, numbers)), "nonfinite loss")
        effects[int(step)] = numbers
    require(set(effects) == {1, 3001, 7001, 7052 if pilot else 30000}, "loss trace")
    require(effects[1][:2] == [0, 0] and effects[3001][:2] == [10, 0] and
            effects[7001][:2] == [10, .05] and effects[7001][2] != 0 and
            effects[7001][3] != 0, "inactive regularizers")
    return dict(hash=sha(ck), effects=effects, seed=i, scene=s)


def freeze():
    frozen = W/"frozen.json"
    require(not frozen.exists(), "already frozen")
    pilot = location("delivery", 0, True)
    proof = verify_training(pilot, "delivery", 0, True)
    require(proof["hash"] == read(pilot/"pass.json")["hash"], "pilot changed")
    require(snapshot() == read(W/"checked.json") == read(pilot/"identity.json"), "changed")
    write(frozen, dict(snapshot=snapshot(), pilot=proof))
    print("Frozen", sha(frozen))


def accepted(s, i):
    p = location(s, i)/"accepted.json"
    r = read(p)
    require(r["freeze"] == sha(W/"frozen.json") and (r["scene"], r["seed"]) == (s, i), p)
    return r


def evaluate(s, i):
    import tempfile
    p = location(s, i)
    require(not (p/"accepted.json").exists(), "already accepted")
    proof = verify_training(p, s, i)
    require(proof["hash"] == read(p/"pass.json")["hash"], "changed checkpoint")
    require(read(p/"identity.json") == read(W/"frozen.json")["snapshot"], "identity")
    ck = checkpoint(p)
    # Separate attempts keep a partial evaluation from being mistaken for a success.
    ev = P(tempfile.mkdtemp(prefix="eval_", dir=p))
    launch(ev, "render", [sys.executable, W/"kit/protocol.py", "render", s, ev, ck])
    ref = A/"ags"/s/"seed0"
    scan = read(ref/"scan.argv.json")
    scan[2] = ev/"export/surface_samples.ply"
    launch(ev, "scan", scan)
    tp = read(ref/"metrics.argv.json")[0]
    launch(ev, "metrics", [tp, METRICS, "-m", ev/"rgb", "--split", "test"], REPO)
    record = validate(ev, s, ev/"scan.log", ck)
    record.update(scene=s, seed=i, freeze=sha(W/"frozen.json"), evaluation=ev,
                  minutes=read(p/"train.exit.json")["seconds"]/60)
    write(ev/"scan.json", record)
    write(p/"accepted.json", record)
    print("ACCEPT", s, i, record, flush=True)


def execute(action, s, i):
    pilot = action == "pilot"
    if pilot:
        require((s, i) == ("delivery", 0), "pilot must be delivery 0")
    p = location(s, i, pilot)
    require(not p.exists() if action != "evaluate" else p.is_dir(), p)
    if not pilot:
        for prev in FORMAL[:FORMAL.index((s, i))]:
            accepted(*prev)
    require(shutil.disk_usage(W).free >= (4 if pilot else 8)*1024**3, "low space")
    require(not subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-compute-apps=pid", "--format=csv,noheader"]).strip(), "GPU busy")
    prepare(s)
    identity = snapshot()
    required = read(W/"checked.json") if pilot else read(W/"frozen.json")["snapshot"]
    require(identity == required, "source, input, environment or protocol changed")
    if action == "evaluate":
        evaluate(s, i)
        return
    p.mkdir(parents=True)
    write(p/"identity.json", identity)
    with (p/"gpu.csv").open("x") as log:
        mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,memory.used,"
                                "utilization.gpu,power.draw", "--format=csv", "-l", "1"], stdout=log)
        try:
            launch(p, "train", command(s, i, pilot), W/"official")
        finally:
            mon.terminate()
            mon.wait()
    record = verify_training(p, s, i, pilot)
    write(p/"pass.json", record)
    if pilot:
        print("PILOT ONLY", record)
    else:
        evaluate(s, i)


def summary():
    result = {}
    fixed = read(FIXED)
    for s in SCENES:
        records = [accepted(s, i) for i in SEEDS]
        scene = {}
        for k in KEYS:
            values = [r[k] for r in records]
            delta = [v - fixed[s][i][k] for i, v in enumerate(values)]
            scene[k] = dict(values=values, mean=stats.mean(values), sd=stats.stdev(values),
                            paired=delta, delta=stats.mean(delta), delta_sd=stats.stdev(delta))
        print(s, scene["F1"])
        result[s] = scene
    write(W/"formal/summary.json", result)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "preview", "pilot", "freeze", "train",
                                           "evaluate", "summary", "status"))
    parser.add_argument("scene", nargs="?", choices=SCENES)
    parser.add_argument("seed", nargs="?", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.action == "status":
        for s, i in FORMAL:
            p = location(s, i)
            print(s, i, "accepted" if (p/"accepted.json").exists() else
                  "inspect" if p.exists() else "pending")
        return
    if a.action == "preview":
        for cmd in [command("delivery", 0, True)] + [command(*pair) for pair in FORMAL]:
            print(shlex.join(cmd))
        return
    with (W/".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "check":
            precheck()
        elif a.action == "freeze":
            freeze()
        elif a.action == "summary":
            summary()
        else:
            require((a.scene, a.seed) in FORMAL, "specify scene and seed")
            execute(a.action, a.scene, a.seed)


if __name__ == "__main__":
    main()
