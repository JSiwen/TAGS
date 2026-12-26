import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]
):
    import icme_m10 as runner


class PlanTests(unittest.TestCase):
    def test_grid(self):
        commands = set()
        for m in runner.methods:
            for s in runner.scenes:
                for i in range(3):
                    out = Path(m) / s / str(i)
                    cmd = list(
                        map(
                            str,
                            runner.command(
                                m, s, i, 30000, Path("input"), out, Path("code")
                            ),
                        )
                    )
                    self.assertIn("30000", cmd)
                    self.assertIn(str(out), cmd)
                    key = "--seed" if m == "gs" else "--machine.seed"
                    self.assertEqual(cmd[cmd.index(key) + 1], str(i))
                    if m == "ags":
                        self.assertIn("ags-mesh", cmd)
                        self.assertNotIn("--load-depth-confidence-masks", cmd)
                    else:
                        self.assertEqual(cmd[cmd.index("-d") + 1], "depths")
                        self.assertIn("--eval", cmd)
                    commands.add(tuple(cmd))
        self.assertEqual(len(commands), 18)

    def test_patch_rejects_ambiguous_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "test.py"
            target.write_text("x = 0\nx = 0\n")
            with self.assertRaises(RuntimeError):
                runner.patch(target, "x = 0", "print(1)\n")
            self.assertEqual(target.read_text(), "x = 0\nx = 0\n")

    def test_delivery_test_views(self):
        self.assertEqual(len(runner.tests), 6)
        self.assertEqual(runner.tests[-1], "DSC_0715.JPG")
