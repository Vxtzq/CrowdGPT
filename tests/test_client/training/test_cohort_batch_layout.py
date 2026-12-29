import unittest

try:
    import numpy as np
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs numpy and torch: {exc}")

import client


class TestCohortBatchLayout(unittest.TestCase):
    def test_repacked_updates_consume_identical_ordered_windows(self):
        md = {"crossCheck": {"flexibleMicrobatch": True}}

        def updates(layout):
            steps, batch, accum = layout
            dataset = client.dataset.StreamingShardDataset.__new__(client.dataset.StreamingShardDataset)
            dataset.tps = 3
            dataset.slot = 17
            dataset.cohort_mode = True
            dataset.n = 41
            dataset.data = np.arange(dataset.n * dataset.tps)
            dataset._pos = dataset.steps_used = 0
            dataset._perm = None
            microbatches = [dataset.get_batch(batch, step=i)[0] for i in range(steps)]
            return [torch.cat(microbatches[i:i + accum]) for i in range(0, steps, accum)]

        baseline = (18, 2, 8)
        expected = updates(baseline)
        for requested in ("1", "4", "auto"):
            actual = updates(client.task_meta._cohort_batch_layout(md, *baseline, 8, requested))
            self.assertEqual(len(expected), len(actual))
            for before, after in zip(expected, actual):
                torch.testing.assert_close(before, after)

        self.assertEqual(client.task_meta._cohort_batch_layout(md, *baseline, 8, "8"), baseline)
        self.assertEqual(client.task_meta._cohort_batch_layout({}, *baseline, 8, "4"), baseline)
