"""Offline protocol checks for the M8 ETH3D adapter."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.icme_m8_scan import metrics, restore_colmap


class ScanTests(unittest.TestCase):
    def test_inverse_transform(self):
        rotation = Rotation.from_rotvec([0.44, 0.1, -0.83])
        t = np.array([0.4, 1.1, -2.1])
        T = np.column_stack([rotation.as_matrix(), t])
        s = 2.3
        xyz = np.array([[0.1, -2.4, 3.2], [3.0, 4.0, 5.0]])
        q = Rotation.from_rotvec([[0.3, -0.7, 0.9], [0.0, 0.0, 0.0]])
        scales = np.log([[1.0, 0.4, 0.1], [2.0, 0.3, 0.2]])
        wxyz = (rotation * q).as_quat()[:, [3, 0, 1, 2]]
        x, rot, restored = restore_colmap(
            s * (rotation.apply(xyz) + t), wxyz, scales + np.log(s), T, s
        )
        np.testing.assert_allclose(x, xyz, atol=1e-8)
        np.testing.assert_allclose(restored, scales, atol=1e-8)
        got = Rotation.from_quat(rot[:, [1, 2, 3, 0]])
        np.testing.assert_allclose(got.as_matrix(), q.as_matrix(), atol=1e-8)

    def test_reject_reflection_or_bad_scale(self):
        for T, s in [(np.diag([1, 1, -1, 1]), 1), (np.eye(4), 0)]:
            with self.assertRaises(RuntimeError):
                restore_colmap(np.ones((1, 3)), np.ones((1, 4)), np.zeros((1, 3)), T, s)

    def test_scan_log(self):
        raw = (
            "Tolerances: 0.01 0.02\nAccuracies: 0.1 0.2\n"
            "Completenesses: 0.1 0.6\nF1-scores: 0.1 0.3\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.log"
            path.write_text(raw)
            self.assertEqual(metrics(path, [0.01, 0.02])[1], (0.02, 0.2, 0.6, 0.3))
            with self.assertRaises(RuntimeError):
                metrics(path, [0.02, 0.01])
            for data in [
                raw + raw,
                raw.replace("0.3", "0.4"),
                raw.replace("0.3", "nan"),
            ]:
                path.write_text(data)
                with self.assertRaises(RuntimeError):
                    metrics(path, [0.01, 0.02])
