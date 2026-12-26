"""P1 research launcher for the frozen ETH3D AutoDL layout. Only use trusted checkpoints."""

import argparse
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path as P

from icme_m8_scan import check, convert, metrics, only, read, save, sha

A = P("/autodl-fs/data")
T = A / "tags_architecture_ablation_20261112"
G = T / "3dgs_seeded"
D = A / "dn-splatter-install/dn-splatter"
C = T / "code"
B = P(__file__).resolve().parent
GP = "/root/miniconda3/envs/gs_env/bin/python"
TP = "/root/miniconda3/envs/TAGS/bin/python"
binpath = D / ".pixi/envs/default/bin"
scenes = ["delivery", "playground", "courtyard"]
methods = ["gs", "ags"]
tests = [f"DSC_{i:04d}.JPG" for i in range(675, 716, 8)]
ts = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]


def launch(cmd, cwd, log):
    cmd = list(map(str, cmd))
    save(log.with_suffix(".argv.json"), cmd)
    print(*cmd, flush=True)
    start = time.time()
    with log.open("x") as f:
        rc = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    save(
        log.with_suffix(".exit.json"),
        {"exit": rc, "start": start, "seconds": time.time() - start},
    )
    check(rc == 0, log)


def patch(p, needle, insert):
    s = p.read_text()
    check(s.count(needle) == 1, needle)
    s = s.replace(needle, insert + needle)
    compile(s, str(p), "exec")
    p.write_text(s)


def masks(data, names):
    import numpy as np
    import open3d as o3d
    from PIL import Image

    sys.path.insert(0, str(C / "scene"))
    from colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    path = data / "sparse_4_xyfixed/0"
    cameras = read_intrinsics_binary(str(path / "cameras.bin"))
    ids = read_extrinsics_binary(str(path / "images.bin"))
    dst = data / "depth_normals_mask"
    dst.mkdir()
    summary = {}
    for im in ids.values():
        cam = cameras[im.camera_id]
        stem = P(im.name).stem
        z = np.load(data / "mono_depth" / (stem + "_aligned.npy")).squeeze()
        normal = (
            np.asarray(
                Image.open(data / "normals_from_pretrain" / (stem + ".png")).convert(
                    "RGB"
                ),
                float,
            )
            / 127.5
            - 1
        )
        check(
            z.shape == normal.shape[:2] == (cam.height, cam.width)
            and cam.model == "PINHOLE",
            stem,
        )
        fx, fy, cx, cy = cam.params
        good = np.isfinite(z) & (z > 0)
        y, x = np.where(good)
        xyz = (
            np.stack([(x + 0.5 - cx) / fx, (y + 0.5 - cy) / fy, np.ones(len(x))], 1)
            * z[good, None]
        )
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=200))
        cloud.orient_normals_towards_camera_location(np.zeros(3))
        target = normal[good]
        dot = (np.asarray(cloud.normals) * target).sum(1) / np.maximum(
            np.linalg.norm(target, axis=1), 1e-8
        )
        mask = np.full(z.shape, 255, np.uint8)
        mask[good] = np.where(dot >= np.cos(np.deg2rad(20)), 0, 255)
        summary[im.name] = [int(good.sum()), int((mask == 0).sum())]
        Image.fromarray(mask).save(dst / (stem + ".png"))
    check(
        sorted(summary) == names and any(0 < b < a for a, b in summary.values()),
        summary,
    )
    save(data / "mask_counts.json", summary)


def prepare(m, s, src, base, expected):
    import numpy as np
    from PIL import Image

    base.mkdir(parents=True)
    names = sorted(p.name for p in (src / "images_4").glob("*.JPG"))
    check(
        len(names) == (44 if s == "delivery" else 38) and names[::8] == expected, names
    )
    inp = base / "input"
    inp.mkdir()
    if m == "gs":
        shutil.copytree(src / "sparse", inp / "sparse")
        (inp / "images_4").symlink_to(src / "images_4")
        prior = (
            src.parent
            / (("delivery_area" if s == "delivery" else s) + "_mono_prior")
            / "scalar"
        )
        (inp / "depths").symlink_to(prior)
        for n in names:
            with Image.open(prior / (P(n).stem + ".png")) as im:
                rgb = Image.open(src / "images_4" / n)
                check(
                    im.size == rgb.size
                    and im.mode in ("I", "I;16")
                    and np.asarray(im).max() > 255,
                    n,
                )
                rgb.close()
        scale_dir = base / "scale_code"
        scale_dir.mkdir()
        for filename in ["make_depth_scale.py", "read_write_model.py"]:
            shutil.copyfile(G / "utils" / filename, scale_dir / filename)
        scale_script = scale_dir / "make_depth_scale.py"
        source = scale_script.read_text()
        old = 'borderMode=cv2.BORDER_REPLICATE)[..., 0]'
        check(source.count(old) == 1, "Unexpected depth calibration source")
        source = source.replace(old, 'borderMode=cv2.BORDER_REPLICATE).reshape(-1)')
        compile(source, str(scale_script), "exec")
        scale_script.write_text(source)
        save(base / "scale_code.json", {str(p): sha(p) for p in scale_dir.glob("*.py")})
        launch(
            [GP, scale_script, "--base_dir", inp, "--depths_dir", prior],
            scale_dir,
            base / "scale.log",
        )
        params = read(inp / "sparse/0/depth_params.json")
        check(set(params) == {P(n).stem for n in names}, params.keys())
        check(
            all(
                math.isfinite(float(z[t]))
                for z in params.values()
                for t in ("scale", "offset")
            )
            and any(v["scale"] > 0 for v in params.values()),
            "scale",
        )
    else:
        orig = A / "icme_dn_inputs" / (s + "_xyfix")
        for q in [
            "images_4",
            "mono_depth",
            "normals_from_pretrain",
            "sparse_4_xyfixed",
        ]:
            shutil.copytree(orig / q, inp / q)
        for n in names:
            check(sha(inp / "images_4" / n) == sha(src / "images_4" / n), n)
        masks(inp, names)
    save(
        base / "split.json",
        {"train": sorted(set(names) - set(expected)), "test": expected},
    )
    save(
        base / "inputs.json",
        {
            str(p): sha(p)
            for q in inp.iterdir()
            if q.is_dir()
            for p in q.rglob("*")
            if p.is_file()
        },
    )


def instrument(m, code):
    if m == "gs":
        patch(
            code / "train.py",
            "            Ll1depth = depth_l1_weight(iteration)",
            """            if iteration < 101 or iteration % 1000 == 0:
                print("M10_DEPTH", iteration, viewpoint_cam.image_name, float(mono_invdepth.min()), float(mono_invdepth.max()), int(depth_mask.sum()), float(Ll1depth_pure), flush=True)
""",
        )
    else:
        p = code / "dn_splatter/data/coolermap_dataparser.py"
        check(
            sha(p)
            == "26efc6e4b2d1665f9f3b8b315eba3f0cb9092776ca68ca1fc2ffd6d39c016ae7",
            p,
        )
        patch(
            p,
            '        metadata.update({"depth_mode": self.config.depth_mode})',
            """        metadata["load_confidence"] = True
        metadata["confidence_filenames"] = [self.config.data/"depth_normals_mask"/(Path(x).stem+".png") for x in image_filenames]
        assert all(p.is_file() for p in metadata["confidence_filenames"])
""",
        )
        patch(
            code / "dn_splatter/regularization_strategy.py",
            "            gt_depth = torch.where(confidence_map > 0, gt_depth, 0).cuda()",
            """            if step <= 7050 or step % 1000 == 0:
                print("M10_FILTER", step, int(depth_mask.sum()), int((depth_mask & (confidence_map <= 0)).sum()), float(confidence_map.min()), float(confidence_map.max()), flush=True)
""",
        )


def command(m, s, i, steps, inp, out, code):
    if m == "gs":
        return [
            GP,
            code / "train.py",
            "-s",
            inp,
            "-m",
            out,
            "-i",
            "images_4",
            "-d",
            "depths",
            "-r",
            "1",
            "--eval",
            "--disable_viewer",
            "--seed",
            i,
            "--iterations",
            steps,
            "--test_iterations",
            steps,
            "--save_iterations",
            steps,
        ]
    return [
        binpath / "ns-train",
        "ags-mesh",
        "--machine.seed",
        i,
        "--max-num-iterations",
        steps,
        "--output-dir",
        out,
        "--experiment-name",
        s + str(i),
        "--pipeline.model.use-depth-loss",
        "True",
        "--pipeline.model.depth-lambda",
        "0.2",
        "--pipeline.model.use-normal-loss",
        "True",
        "--pipeline.model.normal-supervision",
        "mono",
        "--vis",
        "tensorboard",
        "coolermap",
        "--data",
        inp,
        "--images-path",
        "images_4",
        "--colmap-path",
        "sparse_4_xyfixed/0",
        "--downscale-factor",
        "1",
        "--eval-mode",
        "interval",
        "--eval-interval",
        "8",
        "--depth-mode",
        "mono",
        "--load-depths",
        "True",
        "--depth-unit-scale-factor",
        "1",
        "--load-normals",
        "True",
        "--normals-from",
        "pretrained",
        "--normal-format",
        "dsine",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "preview",
            "probe",
            "train",
            "scan",
            "rgb",
            "accept",
            "summary",
        ],
    )
    parser.add_argument("method", choices=methods)
    parser.add_argument("scene", choices=scenes)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    act, m, s, i = args.action, args.method, args.scene, args.seed
    root = P(os.environ["M10"]).resolve()
    base = root / m / s
    inp = base / "input"
    plan = read(B / "ICME_plan_20261218.json")
    plan["tags_test"]["delivery"] = tests
    expected = plan["tags_test"][s]
    src = P(
        plan["delivery_surface"]["source_path"]
        if s == "delivery"
        else plan["tags_src"][s]
    )
    gt = (
        src.parent
        / (
            {
                "delivery": "raw/delivery_area",
                "playground": ".",
                "courtyard": "raw/courtyard",
            }[s]
        )
        / "dslr_scan_eval/scan_alignment.mlp"
    )
    code = base / "code"
    run = base / ("probe" if act == "probe" else "seed" + str(i))
    out = run / "model"
    steps = (100 if m == "gs" else 7052) if act == "probe" else 30000
    cmd = command(m, s, i, steps, inp, out, code)
    if act == "preview":
        import shlex

        print(" ".join(shlex.quote(str(x)) for x in cmd))
        return
    if act == "prepare":
        check(gt.is_file(), gt)
        prepare(m, s, src, base, expected)
        code.mkdir()
        if m == "gs":
            for q in ["scene", "arguments", "utils", "gaussian_renderer"]:
                shutil.copytree(G / q, code / q)
            for q in ["train.py", "render.py"]:
                shutil.copyfile(G / q, code / q)
        else:
            shutil.copytree(D / "dn_splatter", code / "dn_splatter")
        instrument(m, code)
        save(base / "code.json", {str(p): sha(p) for p in code.rglob("*.py")})
        return
    os.environ["PYTHONPATH"] = str(code)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for manifest in (["inputs", "code", "scale_code"] if m == "gs" else ["inputs", "code"]):
        for path, h in read(base / (manifest + ".json")).items():
            check(sha(P(path)) == h, path)
    if act in ("probe", "train"):
        if act == "probe":
            check(i == 0 and s == "delivery", "delivery0 only")
        else:
            check((root / m / "delivery/probe/pass.json").exists(), "probe first")
            check(
                (root / m / "reviewed.txt").read_text().strip()
                == sha(root / m / "freeze.sha256"),
                "review freeze",
            )
        run.mkdir()
        launch(cmd, code, run / "train.log")
        lines = (
            (run / "train.log")
            .read_text(errors="replace")
            .replace("\r", "\n")
            .splitlines()
        )
        tag = "M10_DEPTH" if m == "gs" else "M10_FILTER"
        audit = [l.split(tag)[-1].split() for l in lines if tag in l]
        save(run / "activity.json", audit)
        check(
            any(
                (int(v[-2]) > 0 and 0 < float(v[-1]) < float("inf"))
                if m == "gs"
                else (int(v[0]) >= 7000 and 0 < int(v[2]) < int(v[1]))
                for v in audit
            ),
            "no active supervision",
        )
        ck = (
            out / (f"point_cloud/iteration_{steps}/point_cloud.ply")
            if m == "gs"
            else only(out.rglob(f"step-{steps - 1:09d}.ckpt"))
        )
        if m == "ags":
            check(
                "regularization_strategy: ags-mesh"
                in (ck.parents[1] / "config.yml").read_text(),
                "wrong model",
            )
        save(run / "pass.json", {"model": str(ck), "sha": sha(ck), "steps": steps})
        return
    if act == "summary":
        import statistics as stats

        rows = [read(base / (f"seed{j}") / "accepted.json") for j in range(3)]
        fixed = read(B / "fixed.json")[s]
        result = {}
        for k in ["A", "C", "F1", "PSNR", "SSIM", "LPIPS"]:
            v = [r[k] for r in rows]
            delta = [a - b[k] for a, b in zip(v, fixed)]
            result[k] = {
                "values": v,
                "mean": stats.mean(v),
                "sd": stats.stdev(v),
                "paired": delta,
                "delta": stats.mean(delta),
                "delta_sd": stats.stdev(delta),
            }
        print(result)
        save(base / "summary.json", result)
        return
    info = read(run / "pass.json")
    ck = P(info["model"])
    check(sha(ck) == info["sha"], ck)
    if act == "scan":
        ev = P(plan["evaluator"])
        script = C / "scripts/geometry_debug.py"
        check(
            sha(ev) == plan["evaluator_reference"]
            and sha(script) == plan["export_sha"],
            "protocol",
        )
        ply = ck
        if m == "ags":
            tf = ck.parents[1] / "dataparser_transforms.json"
            save(
                run / "identity.json",
                {str(x): sha(x) for x in [ck, tf, tf.parent / "config.yml"]},
            )
            ply = convert(ck, tf, src, C, run, 3, s, plan, inp)
            conv = read(run / "conversion.json")
            conv["confidence_masks"] = True
            save(run / "conversion.json", conv)
        conf = plan["delivery_surface"].copy()
        conf.update(
            source_path=str(src),
            checkpoint=str(ply),
            method=m + s + str(i),
            max_views=len(expected) + len(read(base / "split.json")["train"]),
            output=str(run),
        )
        save(run / "surface.json", conf)
        launch(
            [
                TP,
                script,
                "--repo",
                C,
                "--config",
                run / "surface.json",
                "--stage",
                "run",
                "--output",
                run / "export",
            ],
            C,
            run / "export.log",
        )
        surf = only(run.glob("export/*/surface_samples.ply"))
        man = read(surf.parent / "manifest.json")
        check(
            man["checkpoint_sha256"] == sha(ply)
            and sorted(v["name"] for v in man["views"])
            == sorted(expected + read(base / "split.json")["train"]),
            "views",
        )
        save(run / "export_manifest.json", man)
        launch(
            [
                ev,
                "--reconstruction_ply_path",
                surf,
                "--ground_truth_mlp_path",
                gt,
                "--voxel_size",
                "0.01",
                "--tolerances",
                ",".join(map(str, ts)),
            ],
            run,
            run / "scan.log",
        )
        save(
            run / "scan.json",
            {
                "rows": metrics(run / "scan.log", ts),
                "surface": sha(surf),
                "gaussians": man["runtime"]["gaussians"],
            },
        )
        return
    rgb = run / "rgb_native" if m == "ags" else out
    if act == "rgb":
        if m == "ags":
            launch(
                [binpath / "python", B / "icme_m8_rgb.py", run], code, run / "rgb.log"
            )
        else:
            launch(
                [
                    GP,
                    code / "render.py",
                    "-m",
                    out,
                    "--iteration",
                    "30000",
                    "--skip_train",
                ],
                code,
                run / "rgb.log",
            )
        check(
            sha(C / "metrics.py")
            == "e355d9166dfd8eb44c3b0dff7295faea3a3bf050295585899833b514d08cfb8e",
            "metrics",
        )
        launch(
            [TP, C / "metrics.py", "-m", rgb, "--split", "test"], C, run / "metrics.log"
        )
        return
    import numpy as np
    from PIL import Image

    v = read(rgb / "per_view.json")["ours_30000"]
    total = read(rgb / "results.json")["ours_30000"]
    for j, n in enumerate(expected):
        fn = (P(n).stem if m == "ags" else f"{j:05d}") + ".png"
        img = Image.open(rgb / "test/ours_30000/gt" / fn)
        check(
            np.array_equal(
                np.array(img.convert("RGB")),
                np.array(Image.open(src / "images_4" / n).convert("RGB")),
            ),
            n,
        )
        check(Image.open(rgb / "test/ours_30000/renders" / fn).size == img.size, n)
        for q in ["PSNR", "SSIM", "LPIPS"]:
            check(
                len(v[q]) == len(expected)
                and math.isfinite(v[q][fn])
                and abs(statistics.mean(v[q].values()) - total[q]) < 1e-5,
                q,
            )
    row = read(run / "scan.json")["rows"][1]
    total.update(A=row[1] * 100, C=row[2] * 100, F1=row[3] * 100, model=info["sha"])
    print(total)
    save(run / "accepted.json", total)


if __name__ == "__main__":
    main()
