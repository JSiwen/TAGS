"""Check native M8 camera registration and render held-out RGB from trusted runs."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from nerfstudio.utils.eval_utils import eval_setup
from PIL import Image


def main(run):
    run = Path(run).resolve()
    out = run / "rgb_native"
    out.mkdir()
    cfg = json.loads((run / "surface.json").read_text())
    identity = json.loads((run / "identity.json").read_text())
    (ck,) = [Path(p) for p in identity if p.endswith(".ckpt")]
    for path in [
        ck,
        ck.parents[1] / "config.yml",
        ck.parents[1] / "dataparser_transforms.json",
    ]:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4194304), b""):
                h.update(block)
        if h.hexdigest() != identity[str(path)]:
            raise RuntimeError("Evaluation input changed: " + str(path))
    manifest = json.loads((run / "export_manifest.json").read_text())
    conv = json.loads((run / "conversion.json").read_text())
    row = {
        "cameras": {v["name"]: v for v in manifest["views"]},
        "test": conv["expected_test"],
        "transform": conv["transform"],
    }
    data = Path(tempfile.mkdtemp(dir="/dev/shm", prefix="m8_native_" + run.name + "_"))
    src = Path(
        conv.get(
            "dn_input",
            Path("/autodl-fs/data/icme_dn_inputs") / (run.name[:-1] + "_xyfix"),
        )
    )
    inputs = ["images_4", "sparse_4_xyfixed", "mono_depth", "normals_from_pretrain"]
    if conv.get("confidence_masks"):
        inputs.append("depth_normals_mask")
    for key in inputs:
        if not (src / key).is_dir() or not any((src / key).iterdir()):
            raise FileNotFoundError(src / key)
        (data / key).symlink_to(src / key, target_is_directory=True)

    def set_directory(config):
        if config.pipeline.datamanager.dataparser.data != src:
            raise ValueError("Checkpoint and source differ")
        config.pipeline.datamanager.dataparser.data = data
        config.pipeline.datamanager.data = data
        # eval_setup recomputes load_dir from the trainer's output location.
        config.output_dir = ck.parents[4]
        config.relative_model_dir = ck.parent
        config.load_dir = ck.parent
        config.load_step = 29999
        return config

    _trainer, pipeline, loaded, step = eval_setup(
        ck.parents[1] / "config.yml",
        test_mode="test",
        update_config_callback=set_directory,
    )
    if int(step) != 29999 or not Path(loaded).samefile(ck):
        raise RuntimeError("Nerfstudio loaded a different checkpoint: " + str(loaded))
    pipeline.eval()
    dm = pipeline.datamanager
    test = dm.eval_dataset
    train = dm.train_dataset

    def names(ds):
        return [Path(p).name for p in ds.image_filenames]

    train_names = names(train)
    test_names = names(test)
    expected = row["test"]
    audit = {
        "train": train_names,
        "test": test_names,
        "checkpoint": str(loaded),
        "step": int(step),
        "samples": [],
        "sandbox": str(data),
    }

    def write():
        (out / "parser_split.json").write_text(json.dumps(audit, indent=2))

    write()
    if sorted(test_names) != expected or sorted(train_names) != sorted(
        set(row["cameras"]) - set(expected)
    ):
        raise RuntimeError(
            "Actual parser split differs from TAGS. See parser_split.json"
        )
    axis = np.diag([1.0, -1.0, -1.0, 1.0])
    T = np.eye(4)
    T[:3] = np.array(row["transform"])
    for ds in [train, test]:
        for i, name in enumerate(names(ds)):
            expected_cam = row["cameras"][name]
            rendered = ds.cameras[i : i + 1]
            expected_pose = (T @ np.linalg.inv(expected_cam["w2c"]) @ axis)[:3]
            expected_pose[:, 3] *= conv["scale"]
            actual = rendered.camera_to_worlds[0].detach().cpu().numpy()
            w, h = int(rendered.width.item()), int(rendered.height.item())
            K = np.array(expected_cam["K"])
            target = [
                K[0, 0] * w / expected_cam["width"],
                K[1, 1] * h / expected_cam["height"],
                (K[0, 2] + 0.5) * w / expected_cam["width"],
                (K[1, 2] + 0.5) * h / expected_cam["height"],
            ]
            found = [
                v.item() for v in (rendered.fx, rendered.fy, rendered.cx, rendered.cy)
            ]
            pose_error = float(np.max(np.abs(expected_pose - actual)))
            pixel_error = float(np.max(np.abs(np.array(target) - found)))
            audit["samples"].append(
                {
                    "name": name,
                    "pose_max_abs": pose_error,
                    "K_max_abs_px": pixel_error,
                    "width": w,
                    "height": h,
                }
            )
            with Image.open(src / "images_4" / name) as image:
                expected_size = image.size
            if (
                (w, h) != expected_size
                or not np.isfinite([pose_error, pixel_error]).all()
                or pose_error > 1e-4
                or pixel_error > 0.05
            ):
                write()
                raise RuntimeError(
                    "Check camera conventions before RGB evaluation: " + name
                )
    write()
    method = out / "test/ours_30000"
    for sub in ["renders", "gt"]:
        (method / sub).mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        for i, name in enumerate(test_names):
            fn = Path(test.image_filenames[i])
            ref = Path(cfg["source_path"]) / "images_4" / name
            with Image.open(fn) as im:
                gt = np.array(im.convert("RGB"))
            with Image.open(ref) as im:
                tag = np.array(im.convert("RGB"))
            if not np.array_equal(gt, tag):
                raise RuntimeError("RGB input differs: " + name)
            cam = test.cameras[i : i + 1].to(pipeline.device)
            rgb = (
                pipeline.model.get_outputs_for_camera(camera=cam)["rgb"].detach().cpu()
            )
            if tuple(rgb.shape) != gt.shape or not torch.isfinite(rgb).all():
                raise RuntimeError("Invalid RGB: " + name)
            pred = (rgb.clamp(0, 1) * 255 + 0.5).to(torch.uint8).numpy()
            Image.fromarray(gt).save(method / "gt" / (Path(name).stem + ".png"))
            Image.fromarray(pred).save(method / "renders" / (Path(name).stem + ".png"))

    audit["sha256"] = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in method.rglob("*.png")
    }
    write()


if __name__ == "__main__":
    main(sys.argv[1])
