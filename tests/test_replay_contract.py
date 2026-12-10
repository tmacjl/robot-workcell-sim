"""A corrupt sensor/control clock must fail verification before integrating the recording."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workcell"))

from verify_parallel import verify


class ReplayClockTest(unittest.TestCase):
    def test_duplicate_frame_time_is_rejected(self):
        fixture = ROOT / "benchmarks/parallel/shortcut"
        with np.load(fixture / "replay.npz", allow_pickle=False) as replay:
            fields = {name: replay[name] for name in replay.files}
        fields["time"][1] = fields["time"][0]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "controls.npz").symlink_to(fixture / "controls.npz")
            np.savez(tmp / "replay.npz", **fields)
            with self.assertRaisesRegex(ValueError, "timestamps"):
                verify(tmp)
