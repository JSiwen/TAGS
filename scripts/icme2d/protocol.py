"""Camera registration and measurement for the frozen ICME 2DGS comparison."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path as P
import random
import shutil
import sys
import tempfile

import numpy as np

W = P(__file__).resolve().parent.parent
A = P(os.environ.get("AGS_ROOT", "/autodl-fs/data/icme_ags_v2_sHQn6WAc"))
SCENES = ("delivery", "playground", "courtyard")
PLAN = A / "kit/ICME_plan_20261218.json"
REPO = P("/autodl-fs/data/tags_architecture_ablation_20261112/code")
METRICS = REPO / "metrics.py"
GEOM = REPO / "scripts/geometry_debug.py"


def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))


def read(path):
    return json.loads(P(path).read_text())


def write(path, obj):
    tmp = P(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4194304), b""):
            h.update(b)
    return h.hexdigest()


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print("ICME_SEED", seed, torch.initial_seed(), flush=True)


def geometry():
    plan = read(PLAN)
    require(sha(GEOM) == plan["export_sha"], GEOM)
    require(sha(METRICS) == "e355d9166dfd8eb44c3b0dff7295faea3a3bf050295585899833b514d08cfb8e", METRICS)
    require(sha(plan["evaluator"]) == plan["evaluator_reference"], "ETH3D")
    spec = importlib.util.spec_from_file_location("frozen_geometry", GEOM)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def reference(s):
    r = A / "ags" / s / "seed0"
    cfg = read(r / "surface.json")
    scan = read(r / "scan.argv.json")
    require(scan[0] == read(PLAN)["evaluator"] and P(scan[4]).is_file(), scan)
    require(scan[5:] == ["--voxel_size", "0.01", "--tolerances", "0.01,0.02,0.05,0.1,0.2,0.5"], scan)
    g = geometry()
    views, pts, radius, _ = g.load_colmap(REPO, P(cfg["source_path"]), cfg)
    ref = read(r / "export_manifest.json")["views"]
    require(len(views) == len(ref) == (44 if s == "delivery" else 38), "camera count")
    for v, a in zip(views, ref):
        for k in ("id", "name", "width", "height", "K", "w2c"):
            require(np.allclose(v[k], a[k], atol=1e-8, rtol=0) if k in ("K", "w2c")
                    else v[k] == a[k], (k, v["name"]))
    return g, cfg, views, pts, radius, scan


def prepare(s):
    from PIL import Image
    base = A / "ags" / s
    src = W / "input" / s
    sparse = src / "sparse/0"
    sparse.mkdir(parents=True, exist_ok=True)
    split = read(base / "split.json")
    names = sorted(split["train"] + split["test"])
    require(names[::8] == split["test"], "test split")
    hashes = read(base / "inputs.json")
    origin = base / "input"
    images = src / "images"
    if not images.exists():
        images.symlink_to(origin / "images_4", target_is_directory=True)
    require(images.resolve() == (origin / "images_4").resolve(), images)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        f = origin / "sparse_4_xyfixed/0" / name
        if not (sparse / name).exists():
            shutil.copyfile(f, sparse / name)
        require(sha(sparse / name) == hashes[str(f)], f)
    g, cfg, views, _, _, _ = reference(s)
    native = g.load_colmap(REPO, src, dict(cfg, max_side=100000))[0]
    require(sorted(v["name"] for v in native) == names, "native cameras")
    src_ref = P(cfg["source_path"]) / "images_4"
    poses = {}
    for v in native:
        name = v["name"]
        img = images / name
        require(sha(img) == hashes[str(origin / "images_4" / name)], img)
        if not img.samefile(src_ref / name):
            require(sha(img) == sha(src_ref / name), "GT mismatch " + name)
        with Image.open(img) as im:
            require(im.size == (v["width"], v["height"]), name)
        a = next(t for t in views if t["name"] == name)
        k = np.array(v["K"])
        k[:2, 2] += .5
        k[:2] *= np.array([[a["width"]/v["width"]], [a["height"]/v["height"]]])
        k[:2, 2] -= .5
        require(np.allclose(k, a["K"], atol=.002, rtol=0), (name, k, a["K"]))
        require(np.allclose(v["w2c"], a["w2c"], atol=1e-6, rtol=0), name)
        poses[P(name).stem] = {key: v[key] for key in ("width", "height", "K", "w2c")}
    write(src / "cameras_native.json", {"poses": poses, "split": split})
    return src


def register(scene, source, out):
    import torch
    data = read(P(source) / "cameras_native.json")
    audit = {}
    for part, cams in [("train", scene.getTrainCameras()), ("test", scene.getTestCameras())]:
        names = sorted(c.image_name for c in cams)
        require(names == sorted(P(n).stem for n in data["split"][part]), part)
        audit[part] = names
        for c in cams:
            v = data["poses"][c.image_name]
            k = np.array(v["K"])
            w, h = c.image_width, c.image_height
            require((w, h) == (v["width"], v["height"]), c.image_name)
            require(np.allclose(c.world_view_transform.T.cpu().numpy(), v["w2c"],
                                atol=1e-4, rtol=0), c.image_name)
            proj = c.projection_matrix
            proj[2, 0] = 2 * (k[0, 2] + .5) / w - 1
            proj[2, 1] = 2 * (k[1, 2] + .5) / h - 1
            c.full_proj_transform = c.world_view_transform @ proj
            p = proj.cpu().numpy()
            actual = [p[0, 0]*w/2, p[1, 1]*h/2, (p[2, 0]+1)*w/2-.5, (p[2, 1]+1)*h/2-.5]
            require(np.allclose(actual, [k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
                                atol=.001, rtol=0), c.image_name)
    audit["camera_sha256"] = sha(P(source) / "cameras_native.json")
    audit["torch_seed"] = torch.initial_seed()
    write(P(out) / "registered.json", audit)
    return audit


def scan_camera(v):
    import math
    import torch
    from scene.cameras import MiniCam
    w, h = v["width"], v["height"]
    k = np.array(v["K"])
    p = torch.zeros((4, 4), device="cuda")
    p[0, 0], p[1, 1] = 2*k[0, 0]/w, 2*k[1, 1]/h
    p[0, 2], p[1, 2] = 2*(k[0, 2]+.5)/w-1, 2*(k[1, 2]+.5)/h-1
    p[2, 2], p[2, 3], p[3, 2] = 100/99.99, -1/99.99, 1.
    m = torch.tensor(v["w2c"], device="cuda", dtype=torch.float32).T.contiguous()
    return MiniCam(w, h, 2*math.atan(h/(2*k[1, 1])), 2*math.atan(w/(2*k[0, 0])),
                   .01, 100., m, m @ p.T)


def fields(pkg, alpha_min):
    inv = pkg["weighted_inv_z"][0].cpu().numpy()
    alpha = pkg["rend_alpha"][0].cpu().numpy()
    require(inv.shape == alpha.shape and np.isfinite(alpha).all(), "invalid raster")
    mask = np.isfinite(inv) & (inv > 1e-8) & (alpha >= alpha_min)
    depth = np.zeros_like(inv)
    depth[mask] = alpha[mask] / inv[mask]
    return dict(depth=depth, mask=mask, alpha=alpha, weighted_invdepth=inv)


def calibration(pipe):
    import torch
    from scene import GaussianModel
    from gaussian_renderer import render
    v = dict(width=80, height=64, K=[[75, 0, 42], [0, 75, 29], [0, 0, 1]],
             w2c=np.eye(4).tolist())
    pc = GaussianModel(0)
    tensor = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")
    pc._xyz = tensor([[0, 0, 2], [0, 0, 4]])
    pc._opacity = tensor([[0], [0]])
    pc._scaling = tensor([[.15, .15], [.3, .3]]).log()
    pc._rotation = tensor([[1, 0, 0, 0]] * 2)
    pc._features_dc = tensor([[[0, 0, 0]]] * 2)
    pc._features_rest = tensor([]).reshape(2, 0, 3)
    pkg = render(scan_camera(v), pc, pipe, tensor([0, 0, 0]))
    b = fields(pkg, .5)
    idx = np.unravel_index(b["alpha"].argmax(), b["alpha"].shape)
    vals = [float(b["alpha"][idx]), float(b["depth"][idx]), float(pkg["surf_depth"][0, 29, 42])]
    require(idx == (29, 42) and np.allclose(vals, [.75, 2.4, 8/3], atol=.001), (idx, vals))
    return vals


def forward(s, out, checkpoint=None):
    import torch
    import torchvision
    from arguments import ModelParams, PipelineParams
    from gaussian_renderer import render
    from scene import Scene, GaussianModel
    from PIL import Image
    g, cfg, views, points, radius, scan = reference(s)
    src = W / "input" / s
    parser = argparse.ArgumentParser()
    mp, pp = ModelParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", str(src), "-m", str(out), "--eval", "-r", "1",
                              "--depth_ratio", "0"])
    pipe = pp.extract(args)
    seed_all(0)
    bg = torch.zeros(3, device="cuda")
    with torch.no_grad():
        test = calibration(pipe)
        model = GaussianModel(3)
        scene = Scene(mp.extract(args), model, shuffle=False)
        audit = register(scene, src, out)
        if checkpoint:
            model.load_ply(str(checkpoint))
        output = out / "export"
        output.mkdir()
        for v in (views if checkpoint else views[:1]):
            pkg = render(scan_camera(v), model, pipe, bg)
            f = fields(pkg, cfg["alpha_min"])
            require(f["mask"].shape == (v["height"], v["width"]), v["name"])
            require(torch.isfinite(pkg["render"]).all().item(), v["name"])
            if checkpoint:
                np.savez(output / (str(v["id"]) + ".npz"), **f, K=v["K"], w2c=v["w2c"])
        report = dict(scene=s, calibration=test, registered=audit, native=len(views),
                      primitives=len(model.get_xyz), torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      peak_bytes=torch.cuda.max_memory_allocated(),
                      valid_pixels=int(f["mask"].sum()))
        if not checkpoint:
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                tmp = P(scratch) / "roundtrip.ply"
                model.save_ply(str(tmp))
                check = GaussianModel(3)
                check.load_ply(str(tmp))
                require(torch.equal(model.get_xyz, check.get_xyz), "PLY round trip")
            print("FORWARD_CHECK", report, flush=True)
            return report
        report["checkpoint"] = sha(checkpoint)
        write(output / "manifest.json", dict(runtime=report, config=cfg, views=views))
        rgb = out / "rgb/test/ours_30000"
        for part in ("gt", "renders"):
            (rgb / part).mkdir(parents=True)
        for c in scene.getTestCameras():
            ref = P(cfg["source_path"]) / "images_4" / (c.image_name + ".JPG")
            with Image.open(ref) as im:
                gt = np.array(im.convert("RGB"))
            tensor = render(c, model, pipe, bg)["render"].permute(1, 2, 0)
            require(torch.isfinite(tensor).all().item() and tuple(tensor.shape) == gt.shape, ref)
            pred = (tensor.clamp(0, 1)*255+.5).to(torch.uint8).cpu().numpy()
            Image.fromarray(gt).save(rgb / "gt" / (c.image_name + ".png"))
            Image.fromarray(pred).save(rgb / "renders" / (c.image_name + ".png"))
    result = g.evaluate(output, views, points, radius, cfg)
    require(result["surface_points"] > 0, "no surface samples")
    g.save_measurements(output, result)
    report["surface"] = sha(output / "surface_samples.ply")
    write(out / "render.json", report)


if __name__ == "__main__":
    action, scene_name, dest, *rest = sys.argv[1:]
    require(scene_name in SCENES, scene_name)
    path = P(dest)
    if action == "check":
        prepare(scene_name)
        write(path / "preflight.json", forward(scene_name, path))
    elif action == "render":
        forward(scene_name, path, P(rest[0]))
    else:
        raise ValueError(action)
