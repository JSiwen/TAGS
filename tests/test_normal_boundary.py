"""CPU-only boundary study checks with synthetic inputs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import normal_boundary as nb
import prepare_lagged_control as lag


class BoundaryTests(unittest.TestCase):
    def test_strict_cross_partitions(self):
        q = np.linspace(.15, 1., 400).reshape(20, 20)
        mask = np.ones_like(q, dtype=bool)
        strict = mask.copy()
        strict[:8] = False
        def partition(m, cuts):
            return {k: (b, t) for k, b, t in nb.regions(q, mask, m, cuts, True)}
        broad = partition(mask, None)
        kept = partition(strict, mask)
        refit = partition(strict, None)
        for p in (kept, refit):
            cells = [b for k, (b, _) in p.items() if k.startswith("z_")]
            self.assertEqual(len(cells), 9)
            np.testing.assert_array_equal(np.sum(cells, axis=0), strict)
        self.assertEqual(broad["prior_z_low"][1], kept["prior_z_low"][1])
        self.assertNotEqual(refit["prior_z_low"][1], kept["prior_z_low"][1])
        with self.assertRaises(ValueError):
            partition(mask, strict)

    def test_scale_offset(self):
        q = np.tile(np.linspace(0.5, 1, 20), (20, 1))
        valid = np.ones_like(q, dtype=bool)
        K = [20, 20, 9.5, 9.5]
        n, mask = nb.from_inverse(q, K, valid)
        other, _ = nb.from_inverse(q * 2, K, valid)
        np.testing.assert_allclose(n[mask], other[mask])
        changed, _ = nb.from_inverse(q + 0.1, K, valid)
        self.assertGreater(nb.angle(n, changed)[mask].mean(), 1)
        valid[4, 4] = False
        _, mask = nb.from_inverse(q, K, valid)
        self.assertFalse(mask[3:6, 3:6].any())

    def test_cpu_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for d in ("fixed", "dsine", "scalar"):
                (root / d).mkdir()
            n = np.zeros((16, 16, 3), np.float32)
            n[..., 2] = 1
            rows, models, inputs, params = [], [f"model{i}" for i in range(9)], [], {}
            for model in models:
                (root / "predictions" / model).mkdir(parents=True)
            for i in range(3):
                name = f"v{i}.JPG"
                v = root / (name + ".npz")
                np.savez(v, ref=n, mask=np.ones((16, 16), bool), strict=np.eye(16, dtype=bool))
                rows.append(dict(view=name, shape_hw=[16, 16], mask_pixels=256,
                                 K=[10, 10, 8, 8], sha256=nb.digest(v)))
                np.save(root / "fixed" / f"v{i}.npy", n)
                dsine = -n.copy()
                dsine[1, 1] = 0
                np.save(root / "dsine" / f"v{i}.npy", dsine)
                params[f"v{i}"] = dict(scale=1, offset=0)
                cv2.imwrite(str(root / "scalar" / f"v{i}.png"), np.full((16, 16), 32768, np.uint16))
                for m in models:
                    p = root / "predictions" / m / (name + ".npz")
                    z = np.ones((16, 16))
                    z[8, 8] = 0
                    np.savez(p, z=z, normals=n.transpose(2, 0, 1))
                    inputs.append(dict(path=p.relative_to(root).as_posix(), sha256=nb.digest(p)))
            args = SimpleNamespace(fixed=root / "fixed", dsine=root / "dsine", prior=root, scan=root,
                                   manifest=root / "ref.json", predictions=root / "predictions",
                                   pred_manifest=root / "pred.json")
            args.manifest.write_text(json.dumps(dict(views=rows)))
            args.pred_manifest.write_text(json.dumps(dict(models=models, views=[r["view"] for r in rows],
                                                          predictions=inputs)))
            (root / "depth_params_corrected.json").write_text(json.dumps(params))
            (root / "calibration_audit.json").write_text(json.dumps(dict(rows=[
                dict(image=r["view"], sparse_samples=15, sparse_inverse_depth_mae=0.02) for r in rows])))
            res = nb.evaluate(args)
            json.dumps(res, allow_nan=False)
            row = res["views"][0]
            self.assertEqual(row["targets"]["fixed_minus_dsine_deg"], -180)
            self.assertEqual(row["targets"]["pixels"], 255)
            self.assertEqual(row["joint"]["pixels"], 246)
            self.assertEqual(row["sfm_samples"], 15)
            self.assertEqual(row["sensitivity"]["against_scan"]["offset_plus"]["deg"], 0)
            args.stratify = True
            for r in rows:
                r["strict_pixels"] = 16
            args.manifest.write_text(json.dumps(dict(views=rows)))
            row = nb.evaluate(args)["views"][0]
            self.assertEqual(row["strict_fixed"]["prior_support"]["pixels"], 12)
            self.assertEqual(row["strict_refit"]["z_mid_grad_mid"]["pixels"], 12)
            self.assertEqual(row["strict_refit"]["z_low_grad_low"]["pixels"], 0)
            v.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                nb.evaluate(args)

    def test_lagged_target(self):
        t = torch.tensor([0., 0., 1.])[:, None, None].expand(3, 1, 2)
        p = torch.tensor([1., 0., 0.])[:, None, None].expand_as(t).requires_grad_()
        state = {}
        valid = torch.tensor([[[1., 0.]]])
        for k in ("camera1", "camera2"):
            target, hit = lag.mix_target(state, k, t, p, valid)
            self.assertIsNone(hit)
            self.assertTrue(torch.equal(target, t))
        target, hit = lag.mix_target(state, "camera1", t, t, valid)
        self.assertFalse(target.requires_grad)
        self.assertTrue(torch.equal(target[:, 0, 1], t[:, 0, 1]))
        self.assertGreater(target[0, 0, 0], 0)
        self.assertTrue(torch.allclose(torch.linalg.norm(target, dim=0), torch.ones(1, 2)))

    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "clean", Path(d) / "lag"
            (src / "experiments").mkdir(parents=True)
            f = src / "experiments/geo_prior.py"
            f.write_text("def loss():\n            gt_n = viewpoint_cam.normal_map.cuda()\n")
            entry = src / "train_optimized.py"
            entry.write_text("engine.run(first_iter, [], saves, checks)")
            (src / "base.patch").write_text("")
            (src / "protocol.json").write_text(json.dumps(dict(mode="clean", sha256=nb.digest(entry))))
            lag.prepare(src, dst)
            lag.verify(src, dst)
            self.assertNotIn("mix_target", f.read_text())
            with self.assertRaises(ValueError):
                lag.prepare(src, dst)
            f.write_text("modified")
            with self.assertRaises(ValueError):
                lag.verify(src, dst)


if __name__ == "__main__":
    unittest.main()
