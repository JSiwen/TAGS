"""CPU regression checks for the 2DGS experiment controller."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def load(name):
    src = Path(__file__).resolve().parents[1] / "scripts" / "icme2d" / (name + ".py")
    spec = importlib.util.spec_from_file_location("icme2d_" + name, src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


proto = load("protocol")
with patch.dict(sys.modules, {"protocol": proto}):
    run = load("run")


class TwoDGS(unittest.TestCase):
    def test_commands(self):
        paths = set()
        for scene, seed in run.FORMAL:
            cmd = run.command(scene, seed)
            self.assertEqual(cmd[cmd.index("--seed") + 1], str(seed))
            self.assertEqual(cmd[cmd.index("--iterations") + 1], "30000")
            self.assertEqual(cmd[cmd.index("--test_iterations") + 1], "-1")
            paths.add(cmd[cmd.index("-m") + 1])
        self.assertEqual(len(paths), 9)
        pilot = run.command("delivery", 0, True)
        self.assertNotIn(pilot[pilot.index("-m") + 1], paths)
        self.assertIn("7052", pilot)

    def test_alpha_and_reciprocal_depth(self):
        class Array:
            def __init__(self, data):
                self.data = np.array(data)

            def cpu(self):
                return self

            def numpy(self):
                return self.data

        data = dict(weighted_inv_z=[Array([.3125, .25, 0, .8, np.nan])],
                    rend_alpha=[Array([.75, .5, .8, .49, 1.])])
        result = proto.fields(data, .5)
        np.testing.assert_allclose(result["depth"], [2.4, 2., 0, 0, 0])
        np.testing.assert_array_equal(result["mask"], [True, True, False, False, False])

    def test_probe_rejects_inactive_loss_and_wrong_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ck = run.checkpoint(root, True)
            ck.parent.mkdir(parents=True)
            ck.write_bytes(b"fixture")
            proto.write(root / "train.exit.json", {"exit": 0})
            proto.write(root / "train.argv.json", run.command("delivery", 0, True))
            reg = root / "model/registered.json"
            proto.write(reg, {"torch_seed": 0})
            log = root / "train.log"
            msg = ("ICME_SEED 0 0\nICME_EFFECT 1 0 0 0 0 1\n"
                   "ICME_EFFECT 3001 10 0 0.1 0 1\n"
                   "ICME_EFFECT 7001 10 0.05 0.1 0.2 1\n"
                   "ICME_EFFECT 7052 10 0.05 0.1 0.2 1\nTraining complete.\n")
            log.write_text(msg)
            self.assertEqual(run.verify_training(root, "delivery", 0, True)["hash"], proto.sha(ck))
            log.write_text(msg.replace("0.2", "0"))
            with self.assertRaises(RuntimeError):
                run.verify_training(root, "delivery", 0, True)
            log.write_text(msg)
            proto.write(reg, {"torch_seed": 2})
            with self.assertRaises(RuntimeError):
                run.verify_training(root, "delivery", 0, True)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(run, "W", Path(folder)):
            run.location("delivery", 0).mkdir(parents=True)
            with self.assertRaises(RuntimeError):
                run.execute("train", "delivery", 0)


if __name__ == "__main__":
    unittest.main()
