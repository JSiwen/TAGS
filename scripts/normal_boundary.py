"""Compare fixed and predicted normal targets to independently fitted scan normals."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def unit(v, shape):
    require(v.shape == (*shape, 3), v.shape)
    length = np.linalg.norm(v, axis=-1)
    valid = np.isfinite(length) & (length > 1e-6)
    a = np.zeros_like(v, dtype=np.float32)
    a[valid] = v[valid] / length[valid, None]
    return a, valid


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


def stencil(mask):
    return cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8"),
                     borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)


def from_inverse(q, intrinsics, mask):
    """Finite differences on interior pixels. Use a common interior for perturbations."""
    fx, fy, cx, cy = intrinsics
    require(fx > 0 and fy > 0 and np.isfinite(intrinsics).all(), "K")
    v, u = np.indices(q.shape, dtype=np.float64)
    xyz = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1)
    ok = (q > 1e-6) & mask
    xyz /= np.where(ok, q, 1)[..., None]
    du = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    dv = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    n = np.zeros_like(xyz)
    n[1:-1, 1:-1] = np.cross(du, dv) / 4
    a, good = unit(n, q.shape)
    return a, good & stencil(ok)


def summarize(arrays, valid):
    count = int(valid.sum())
    if not count:
        return {"pixels": 0}
    result = {"pixels": count}
    for name, a in arrays.items():
        b = a[valid]
        result[name] = dict(deg=float(b.mean(dtype=np.float64)),
                            below30_pct=float(100 * (b < 30).mean()))
    if "fixed" in arrays and "dsine" in arrays:
        result["fixed_minus_dsine_deg"] = result["fixed"]["deg"] - result["dsine"]["deg"]
    return result


def diagnostic(q, valid, scan, fixed, mask, K):
    base, keep = from_inverse(q, K, valid)
    keep &= mask
    require(keep.any(), "No interior support")
    drift = angle(base, fixed)
    require(float(drift[keep].mean()) < 0.25, "Cached target disagrees with back-projection")
    perturb = float(np.median(q[keep])) * 0.05
    variants = {"nominal": angle(base, scan)}
    support = {"nominal": int(keep.sum())}
    # Retain the same support for all four comparisons.
    common = keep.copy()
    for name, alt in [("scale_x2", q * 2), ("offset_minus", q - perturb),
                      ("offset_plus", q + perturb)]:
        n, ok = from_inverse(alt, K, valid)
        common &= ok
        support[name] = int((ok & keep).sum())
        variants[name] = angle(n, scan)
    require(common.any(), "No common offset support")
    return dict(offset_abs=perturb, retained=support, cached_drift_deg=float(drift[keep].mean()),
                against_scan=summarize(variants, common))


def regions(q, valid, mask, cut_mask=None, cross=False):
    """Separate splits. Near/far and gradient labels come from the monocular prior."""
    base = mask & stencil(valid)
    require(base.any(), "No valid depth neighborhoods")
    fit = base if cut_mask is None else cut_mask & stencil(valid)
    require(not (base & ~fit).any(), "Cut domain must contain the scoring domain")
    z = 1 / np.where(valid, q, 1.)
    dz = np.log(z)
    gy, gx = np.gradient(dz)
    grad = np.hypot(gy, gx)
    yield "prior_support", base, {}
    parts = {}
    for key, values in (("log_depth_gradient", grad), ("prior_z", z)):
        lo, hi = np.quantile(values[fit], [1/3, 2/3])
        cuts = dict(lo=float(lo), hi=float(hi))
        parts[key] = {}
        # With ties an outer group may be empty. Keep that fact in the result.
        for suffix, sel in [("low", values < lo), ("mid", (values >= lo) & (values <= hi)),
                            ("high", values > hi)]:
            chosen = base & sel
            parts[key][suffix] = chosen
            yield key + "_" + suffix, chosen, cuts
    if cross:
        for level, depth_mask in parts["prior_z"].items():
            for slope, grad_mask in parts["log_depth_gradient"].items():
                yield "z_" + level + "_grad_" + slope, depth_mask & grad_mask, {}


def outputs(pred_dir, view, scan, hashes, models, inputs):
    """Match the nine-model rendered-normal comparison on the archived views."""
    values = {}
    good = np.ones(scan.shape[:2], bool)
    for model in models:
        name = Path(model).name
        p = pred_dir / name / (view + ".npz")
        inputs[str(p)] = digest(p)
        require(inputs[str(p)] == hashes["predictions/" + name + "/" + p.name], p)
        with np.load(p, allow_pickle=False) as z:
            a = np.moveaxis(z["normals"], 0, -1)
            depth = z["z"].squeeze()
        require(a.shape == scan.shape and depth.shape == good.shape, p)
        normal_len = np.linalg.norm(a, axis=-1)
        ok = np.isfinite(depth) & (depth > 1e-6) & (np.abs(normal_len - 1) < 1e-3)
        good &= stencil(ok)
        values[name] = angle(a, scan)
    return values, good


def evaluate(args):
    hashes = {}
    stratify = getattr(args, "stratify", False)
    require(not stratify or args.prior is not None, "Stratification needs --prior")

    def read(p):
        hashes[str(p)] = digest(p)
        return json.loads(p.read_text(encoding="utf8"))

    ref = read(args.manifest)
    views = ref["views"]
    names = [r["view"] for r in views]
    require(names and len(set(names)) == len(names), "Duplicate or missing views")
    require(all(Path(n).name == n for n in names), "Expected image basenames")
    require(len({Path(n).stem for n in names}) == len(names), "Duplicate stems")
    fit = {}
    if args.prior:
        params = read(args.prior / "depth_params_corrected.json")
        audit = args.prior / "calibration_audit.json"
        if audit.is_file():
            fit = {r["image"]: r for r in read(audit)["rows"]}
    if args.predictions:
        pred = read(args.pred_manifest)
        require(pred["views"] == names, "View order mismatch")
        ph = {r["path"]: r["sha256"] for r in pred["predictions"]}
        require(len(set(Path(m).name for m in pred["models"])) == 9, "Expected nine models")
        require(len(pred["models"]) == 9 and len(ph) == 9 * len(names), "Missing predictions")
    results = []
    for r in views:
        view = r["view"]
        stem = Path(view).stem
        shape = tuple(r["shape_hw"])
        path = args.scan / (view + ".npz")
        hashes[str(path)] = digest(path)
        require(hashes[str(path)] == r["sha256"], path)
        with np.load(path, allow_pickle=False) as z:
            scan, ok = unit(z["ref"], shape)
            mask = z["mask"].astype(bool)
            if stratify:
                strict = z["strict"]
                require(strict.shape == shape and strict.dtype == np.bool_, view)
                require(strict.sum() == r["strict_pixels"] and not (strict & ~mask).any(),
                        "Invalid strict scan subset: " + view)
        require(mask.shape == shape and mask.sum() == r["mask_pixels"] and ok[mask].all(), view)
        row = dict(view=view, shape_hw=shape, scan_pixels=int(mask.sum()))
        maps = {}
        support = mask.copy()
        for key, folder in (("fixed", args.fixed), ("dsine", args.dsine)):
            target = folder / (stem + ".npy")
            hashes[str(target)] = digest(target)
            a = np.load(target, allow_pickle=False)
            require(a.dtype == np.float32, target)
            normal, valid = unit(a, shape)
            if key == "fixed":
                fixed = normal
            row[key + "_on_scan"] = int((mask & valid).sum())
            support &= valid
            maps[key] = angle(normal, scan)
        require(support.any(), view)
        row["targets"] = summarize(maps, support)
        common = support.copy()
        if args.predictions:
            rendered, valid = outputs(args.predictions, view, scan, ph, pred["models"], hashes)
            row["rendered_only"] = summarize(rendered, mask & valid)
            maps.update(rendered)
            common &= valid
            require(common.any(), "No target and prediction overlap")
            row["joint"] = summarize(maps, common)
        if args.prior:
            depth = args.prior / "scalar" / (stem + ".png")
            hashes[str(depth)] = digest(depth)
            a = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED)
            require(a is not None and a.shape == shape and a.dtype == np.uint16, depth)
            par = params[stem]
            q = a.astype(np.float32) / 65535 * par["scale"] + par["offset"]
            require(np.isfinite(q).all() and par["scale"] > 0, stem)
            valid = (a > 0) & (q > 1e-6)
            def scores(domain, cuts_from=None):
                bins = regions(q, valid, domain, cut_mask=cuts_from, cross=stratify)
                return {k: dict(cuts=cuts, **summarize(maps, selected))
                        for k, selected, cuts in bins}

            row["regions"] = scores(common)
            if stratify:
                row["strict_fixed"] = scores(common & strict, common)
                row["strict_refit"] = scores(common & strict)
            row["sensitivity"] = diagnostic(q, valid, scan, fixed, support, r["K"])
            row["sfm_fit_mae"] = fit.get(view, {}).get("sparse_inverse_depth_mae")
            row["sfm_samples"] = fit.get(view, {}).get("valid_sparse_samples", fit.get(view, {}).get("sparse_samples"))
        results.append(row)
    gaps = np.array([r["targets"]["fixed_minus_dsine_deg"] for r in results])
    summary = {"fixed_minus_dsine_deg": float(gaps.mean())}
    for source in ("fixed", "dsine"):
        summary[source + "_deg"] = float(np.mean([r["targets"][source]["deg"] for r in results]))
    if args.predictions:
        for section in ("joint", "rendered_only"):
            summary[section] = {name: float(np.mean([r[section][name]["deg"] for r in results]))
                                for name in results[0][section] if name != "pixels" and
                                isinstance(results[0][section][name], dict)}
    if len(results) > 1:
        summary["omit_view_deg"] = dict(zip(names, ((gaps.sum()-gaps)/(len(gaps)-1)).tolist()))
    if args.prior and len(results) >= 3 and all(r["sfm_fit_mae"] is not None for r in results):
        errors = np.array([r["sfm_fit_mae"] for r in results], float)
        for metric, vals in [("fixed", [r["targets"]["fixed"]["deg"] for r in results]),
                             ("difference", gaps)]:
            if np.isfinite(errors).all() and errors.std() > 0 and np.std(vals) > 0:
                summary["descriptive_pearson_sfm_" + metric] = float(np.corrcoef(errors, vals)[0, 1])
    return dict(summary=summary, views=results, inputs_sha256=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stratify", action="store_true",
                        help="Add depth by gradient cells and strict scan sensitivity")
    for name in ("manifest", "scan", "fixed", "dsine", "out", "prior", "predictions", "pred-manifest"):
        parser.add_argument("--" + name, type=Path, required=name not in ("prior", "predictions", "pred-manifest"))
    args = parser.parse_args()
    if bool(args.predictions) != bool(args.pred_manifest):
        parser.error("Use --predictions and --pred-manifest together")
    report = evaluate(args)
    payload = json.dumps(report, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf8") as f:
        f.write(payload + "\n")
    print(args.out, report["summary"])
