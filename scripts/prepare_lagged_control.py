"""Prepare an isolated previous-visit normal control without editing the source run."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def mix_target(cache, key, target, pred, valid):
    """Mix only valid detached normals from a previous visit to this training camera."""
    import torch
    previous = cache.get(key)
    cache[key] = (pred.detach().cpu().clone(), valid.detach().bool().cpu().clone())
    if previous is None:
        return target, None
    last, mask = previous
    blended = 0.75 * target + 0.25 * last.to(target)
    blended = torch.nn.functional.normalize(blended, dim=0, eps=1e-6)
    return torch.where(mask.to(target.device), blended, target), mask


def patch(text):
    anchor = "            gt_n = viewpoint_cam.normal_map.cuda()"
    if text.count(anchor) != 1:
        raise ValueError("Expected one external normal target assignment")
    code = """
            if not hasattr(self, "_previous_normals"):
                self._previous_normals = {}
            key = (viewpoint_cam.image_name, tuple(gt_n.shape))
            gt_n, previous_mask = mix_target(
                self._previous_normals, key, gt_n, pred_n, pred_normal_mask
            )
            if previous_mask is not None and not hasattr(self, "_mix_logged"):
                print("LAGGED_NORMAL_ACTIVE", __file__, key, iteration, flush=True)
                self._mix_logged = True"""
    return "from .lagged_control import mix_target\n" + text.replace(anchor, anchor + code)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    paths = list(folder.rglob("*.py")) + [folder / "protocol.json", folder / "base.patch"]
    return {p.relative_to(folder).as_posix(): digest(p) for p in paths}


def prepare(src, dst):
    src, dst = src.resolve(), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a separate, unused destination")
    protocol = json.loads((src / "protocol.json").read_text())
    entry = src / "train_optimized.py"
    if (protocol["mode"] != "clean" or digest(entry) != protocol["sha256"] or
            "engine.run(first_iter, []," not in entry.read_text()):
        raise ValueError("Expected the frozen, test-feedback-isolated launcher")
    path = Path("experiments/geo_prior.py")
    code = patch((src / path).read_text())
    compile(code, str(path), "exec")
    before = inventory(src)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dst / path).write_text(code)
    shutil.copyfile(__file__, dst / "experiments/lagged_control.py")
    record = dict(source=str(src), original=before, generated=inventory(dst),
                  previous_weight=0.25, key=["image_name", "shape"])
    with (dst / "lagged.json").open("x") as f:
        json.dump(record, f, indent=2)


def verify(src, dst):
    record = json.loads((dst / "lagged.json").read_text())
    if record["source"] != str(src.resolve()) or record["original"] != inventory(src):
        raise ValueError("Clean protocol changed")
    if record["generated"] != inventory(dst):
        raise ValueError("Lagged protocol changed")
    if (dst / "experiments/geo_prior.py").read_text() != patch((src / "experiments/geo_prior.py").read_text()):
        raise ValueError("Target update mismatch")
    if digest(Path(__file__)) != digest(dst / "experiments/lagged_control.py"):
        raise ValueError("Control implementation mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.destination)
    verify(args.source, args.destination)
    print("Verified lagged variant", digest(args.destination / "lagged.json"))
