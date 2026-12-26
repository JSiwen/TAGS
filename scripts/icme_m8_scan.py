"""ICME scan handoff. Run with the TAGS python. Trusted local checkpoints only."""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path as P


def check(ok, msg):
    if not ok:
        raise RuntimeError(str(msg))


def need(p):
    check(p.is_file() and p.stat().st_size, p)
    return p


def read(p):
    return json.loads(need(p).read_text())


def save(p, x):
    p.write_text(json.dumps(x, indent=2, default=str))


def sha(p):
    h = hashlib.sha256()
    with need(p).open("rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def only(seq):
    a = list(seq)
    check(len(a) == 1, ("Expected one match", a))
    return a[0]


def run(cmd, log):
    print(*cmd, flush=True)
    with log.open("w") as f:
        subprocess.run(
            list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, check=True
        )


def metrics(log, ts):
    def row(k):
        v = list(
            map(
                float,
                only(
                    re.findall("^" + k + r":\s*(.*)$", log.read_text(), re.MULTILINE)
                ).split(),
            )
        )
        check(len(v) == len(ts) and all(0 <= x <= 1 for x in v), k)
        return v

    check(row("Tolerances") == ts, "threshold mismatch")
    out = list(zip(ts, row("Accuracies"), row("Completenesses"), row("F1-scores")))
    for _, a, c, f in out:
        check(abs(f - (2 * a * c / (a + c) if a + c else 0)) < 1e-5, "invalid F1")
    return out


def restore_colmap(means, quats, log_scales, transform, scale):
    """Undo x_ns = scale * (R @ x_colmap + t). Both inputs and outputs use wxyz."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    matrix = np.asarray(transform, dtype=float)
    check(matrix.shape in ((3, 4), (4, 4)), "bad transform shape")
    R, t = matrix[:3, :3], matrix[:3, 3]
    check(
        scale > 0
        and np.isfinite(scale)
        and np.isfinite(matrix).all()
        and np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-5)
        and abs(np.linalg.det(R) - 1) < 1e-5,
        "bad transform",
    )
    check(
        means.shape == log_scales.shape == (len(quats), 3)
        and quats.shape == (len(means), 4),
        "invalid Gaussian shapes",
    )
    rot = (
        Rotation.from_matrix(R.T) * Rotation.from_quat(quats[:, [1, 2, 3, 0]])
    ).as_quat()[:, [3, 0, 1, 2]]
    return (means / scale - t) @ R, rot, log_scales - np.log(scale)


def convert(ck, tf, src, repo, out, degree, scene, plan, dn_input):
    import numpy as np
    import torch
    from plyfile import PlyData, PlyElement

    spec = importlib.util.spec_from_file_location(
        "loader", repo / "scene/colmap_loader.py"
    )
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    def poses(d):
        return {
            i.name: np.r_[i.qvec, i.tvec]
            for i in loader.read_extrinsics_binary(str(d / "images.bin")).values()
        }

    a = poses(src / "sparse/0")
    sparse = dn_input / "sparse_4_xyfixed/0"
    b = poses(sparse)
    check(
        len(a) == {"delivery": 44, "electro": 45}.get(scene, 38)
        and a.keys() == b.keys()
        and all(np.allclose(a[k], b[k], rtol=0, atol=1e-6) for k in a),
        "COLMAP pose mismatch",
    )
    test = sorted(a)[::8]
    check(test == plan["tags_test"][scene], test)
    j = read(tf)
    T = np.array(j["transform"], float)[:3, :4]
    s = float(j["scale"])
    ids = loader.read_extrinsics_binary(str(sparse / "images.bin"))
    check(sorted(ids[k].name for k in sorted(ids)[::8]) == test, "parser split")
    old = loader.read_extrinsics_binary(str(src / "sparse/0/images.bin"))
    oldcams = loader.read_intrinsics_binary(str(src / "sparse/0/cameras.bin"))
    newcams = loader.read_intrinsics_binary(str(sparse / "cameras.bin"))
    for i, im in ids.items():
        u, v = oldcams[old[i].camera_id], newcams[im.camera_id]
        check(old[i].name == im.name and u.model == v.model == "PINHOLE", im.name)
        check(
            np.allclose(
                u.params * np.array([v.width / u.width, v.height / u.height] * 2),
                v.params,
                rtol=0,
                atol=0.05,
            ),
            im.name,
        )
    # Trusted user checkpoints only. This deployment uses PyTorch 1.12.
    obj = torch.load(str(ck), map_location="cpu")
    check(obj["step"] == 29999, "wrong step")
    state = obj["pipeline"]

    def get(k):
        x = (
            only(v for name, v in state.items() if name.endswith("gauss_params." + k))
            .detach()
            .float()
            .numpy()
        )
        check(np.isfinite(x).all(), k)
        return x

    x, rot, scale = restore_colmap(get("means"), get("quats"), get("scales"), T, s)
    opacity = get("opacities").reshape(-1)
    check(
        np.isfinite(x).all() and np.isfinite(scale).all() and len(x) > 0,
        "invalid points",
    )
    names = ["x", "y", "z", "nx", "ny", "nz"]
    for prefix, n in [("f_dc", 3), ("f_rest", 3 * ((degree + 1) ** 2 - 1))]:
        names += [prefix + "_" + str(i) for i in range(n)]
    names += [
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    v = np.zeros(len(x), dtype=[(k, "f4") for k in names])
    for k, col in zip(names[:3], x.T):
        v[k] = col
    v["opacity"] = opacity
    for k, col in zip(names[-7:], list(scale.T) + list(rot.T)):
        v[k] = col
    p = out / "dn_geometry_only.ply"
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(p))
    save(
        out / "conversion.json",
        {
            "step": obj["step"],
            "count": len(x),
            "expected_test": test,
            "dn_input": str(dn_input),
            "scale": s,
            "transform": T.tolist(),
            "note": "Geometry only. Zero SH. Verify actual parser split, pose transform and run completion before publication.",
        },
    )
    return p


def evaluate(name, base, followup=None):
    import time

    start = time.time()
    scene, seed = name[:-1], int(name[-1])
    check(scene in ("electro", "playground", "courtyard") and seed in range(3), name)
    tmp = P("/root/autodl-tmp")
    data = P("/autodl-fs/data")
    repo = data / "tags_architecture_ablation_20261112/code"
    planfile = tmp / "icme_cmd_zomKYx/ICME_plan_20261218.json"
    check(
        sha(planfile)
        == "c273b347b14bdb5483af60a1ae7d0c9d7d5b37664537b69339ee30205938695f",
        "plan",
    )
    plan = read(planfile)
    ev = P(plan["evaluator"])
    script = repo / "scripts/geometry_debug.py"
    check(
        sha(ev) == plan["evaluator_reference"] and sha(script) == plan["export_sha"],
        "protocol",
    )
    logs = tmp / "icme_m8_batch_20261223/logs"
    receipt = logs / (name + ".exit.json")
    train = logs / (name + ".log")
    inputs = [script, ev, planfile, P(__file__).resolve()]
    dn_input = data / "icme_dn_inputs" / (scene + "_xyfix")
    extra = []
    if followup is not None:
        info = read(followup)
        ck = P(info["model"])
        train = followup.parent / "train.log"
        argv = info["command"]
        check(
            info["exit_code"] == 0
            and read(followup.parent / "argv.json") == argv
            and argv[argv.index("--machine.seed") + 1] == str(seed),
            "invalid receipt",
        )
        check(scene in ck.parts and ck.name == "step-000029999.ckpt", ck)
        dn_input = P(argv[argv.index("--data") + 1])
        check(dn_input.name in {scene + "_xyfix", scene + "_noflip"}, dn_input)
        expected = list(plan["commands"][name])
        for flag in ("--data", "--output-dir", "--experiment-name"):
            expected[expected.index(flag) + 1] = argv[argv.index(flag) + 1]
        check(argv == expected, "training arguments differ from plan")
        experiment = (
            P(argv[argv.index("--output-dir") + 1])
            / argv[argv.index("--experiment-name") + 1]
        )
        check(only(experiment.rglob("step-000029999.ckpt")) == ck, ck)
        extra = [followup, followup.parent / "argv.json"]
        if dn_input.name.endswith("_noflip"):
            frozen = followup.parent / "inputs.json"
            check(read(frozen)["input"] == str(dn_input), frozen)
            extra.append(frozen)
        else:
            frozen = followup.parents[4] / (scene + ".checked.json")
            extra.append(frozen)
        provenance = read(frozen)
        check(
            provenance["input"] == str(dn_input)
            and provenance["test"] == plan["tags_test"][scene],
            frozen,
        )
        check(
            len(provenance["files"]) == (138 if scene == "electro" else 117)
            and all(sha(P(p)) == h for p, h in provenance["files"].items()),
            "input hashes",
        )
    elif name == "electro0":
        root = tmp / "icme_m8_20261223_retry1"
        train = root / "electro_seed0.log"
        ck = only(root.rglob("step-000029999.ckpt"))
    else:
        info = read(receipt)
        ck = P(info["checkpoint"])
        check(
            info["key"] == name
            and info["exit_code"] == 0
            and info["verified"]
            and only(P(info["root"]).rglob("step-000029999.ckpt")) == ck,
            receipt,
        )
        extra = [receipt, logs / (name + ".command.json")]
    log = train.read_text(errors="replace")
    check(
        "Training Finished" in log
        and "29999" in log
        and "Traceback (most recent call last)" not in log,
        train,
    )
    runroot = ck.parents[1]
    cfgfile = runroot / "config.yml"
    tf = runroot / "dataparser_transforms.json"
    txt = cfgfile.read_text()
    for key, value in {
        "seed": seed,
        "max_num_iterations": 30000,
        "depth_lambda": 0.2,
        "normal_lambda": 0.1,
        "eval_interval": 8,
        "eval_mode": "interval",
        "normal_format": "dsine",
        "normal_supervision": "mono",
        "depth_mode": "mono",
        "use_normal_loss": "true",
        "use_depth_loss": "true",
    }.items():
        check(
            re.search(r"(?m)^\s*" + key + ": " + re.escape(str(value)) + r"\s*$", txt),
            (cfgfile, key),
        )
    check(dn_input.name in txt and "sparse_4_xyfixed" in txt, cfgfile)
    raw = {
        "electro": "eth3d_electro/raw/electro/electro_dslr_scan_eval/electro",
        "playground": "eth3d_playground/playground",
        "courtyard": "eth3d_courtyard/raw/courtyard",
    }
    gt = data / raw[scene] / "dslr_scan_eval/scan_alignment.mlp"
    src = P(plan["tags_src"][scene])
    out = base / name
    out.mkdir()
    # Large intermediates must outlive the scan. Keep their paths for the evidence archive.
    scratch = P(tempfile.mkdtemp(prefix="m8_" + name + "_", dir="/dev/shm"))
    print(name, scratch, flush=True)
    inputs.extend([train, ck, cfgfile, tf, gt, *extra])
    for path in [cfgfile, tf, train, *extra]:
        shutil.copyfile(path, out / path.name)
    inputs.extend(
        [repo / "scene/colmap_loader.py", *sorted(gt.parent.glob("scan*.ply"))]
    )
    identity = {str(p): sha(p) for p in inputs}
    if followup is not None:
        check(identity[str(ck)] == info["sha256"], "model hash")
    save(out / "identity.json", identity)
    conf = plan["delivery_surface"].copy()
    n = 45 if scene == "electro" else 38
    ply = convert(ck, tf, src, repo, scratch, conf["sh_degree"], scene, plan, dn_input)
    shutil.copyfile(scratch / "conversion.json", out / "conversion.json")
    conf.update(
        source_path=str(src),
        max_views=n,
        checkpoint=str(ply),
        output=str(scratch),
        method=name + "_dn",
    )
    save(out / "surface.json", conf)
    run(
        [
            sys.executable,
            script,
            "--repo",
            repo,
            "--config",
            out / "surface.json",
            "--stage",
            "run",
            "--output",
            scratch / "export",
        ],
        out / "export.log",
    )
    surface = only(scratch.glob("export/*/surface_samples.ply"))
    manifest = read(surface.parent / "manifest.json")
    check(
        len(manifest["views"]) == n and manifest["checkpoint_sha256"] == sha(ply),
        "render check",
    )
    check(
        manifest["runtime"]["gaussians"] == read(out / "conversion.json")["count"],
        "count",
    )
    for path in surface.parent.iterdir():
        if path.suffix in (".json", ".csv", ".log", ".txt", ".md"):
            shutil.copyfile(path, out / ("export_" + path.name))
    ts = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    scan = [
        ev,
        "--reconstruction_ply_path",
        surface,
        "--ground_truth_mlp_path",
        gt,
        "--voxel_size",
        "0.01",
        "--tolerances",
        ",".join(map(str, ts)),
    ]
    run(scan, out / "scan.log")
    rows = metrics(out / "scan.log", ts)
    save(
        out / "scan_record.json",
        {
            "command": scan,
            "surface_sha256": sha(surface),
            "model": ck,
            "model_sha256": identity[str(ck)],
            "scene": scene,
            "seed": seed,
            "rows": rows,
            "seconds": time.time() - start,
            "training_exit": None if name == "electro0" and followup is None else 0,
            "provisional": scene == "electro",
        },
    )
    print(name, rows[1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key",
        choices=[
            s + str(i) for s in ("courtyard", "playground", "electro") for i in range(3)
        ],
    )
    parser.add_argument("output_base", type=P)
    parser.add_argument(
        "--trained", type=P, help="Optional follow-up trained.json receipt"
    )
    args = parser.parse_args()
    evaluate(
        args.key,
        args.output_base.resolve(),
        args.trained.resolve() if args.trained else None,
    )
