"""Artificial inputs check that the public replay paths use the local calibration."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import paired_draws as draws
import paired_ivim as paired
import paired_patterns as patterns


class GeneratedReplayTests(unittest.TestCase):
    def test_controlled_input(self):
        mask = np.zeros((200, 200), dtype=int)
        mask[90:110, 90:110] = 8
        generated = {"TissueType": mask, "gtDWIs": np.ones((200, 200, 8)),
                     "IVIMParam": np.tile([.1, .001, .016], (200, 200, 1))}
        def fake_read(path, allow_pickle):
            self.assertFalse(allow_pickle)
            return generated[path.stem.split("_")[1]].copy()
        with patch.object(np, "load", fake_read):
            ref = paired.simulate(Path("generated"), 1, .8)
            other = paired.simulate(Path("generated"), 1, .6)
            self.assertFalse(np.array_equal(ref[0], other[0]))
            xs = list(draws.inputs(Path("generated"), 1, ref, .8))
            self.assertEqual(len(xs), 5)
            np.testing.assert_array_equal(xs[0], ref[0])
            for x in xs[1:]:
                self.assertFalse(np.array_equal(xs[0], x))
            _, truth, tumor, rim, core = ref
            _, expected = patterns.synthesize(generated["IVIMParam"][tumor], tumor, rim, 1, 0, False)
            np.testing.assert_array_equal(expected, truth[tumor])
            np.testing.assert_array_equal(rim | core, tumor)
            self.assertFalse((rim & core).any())
