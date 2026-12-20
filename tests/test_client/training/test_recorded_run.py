"""One real training task, recorded once, replayed offline.

tests/fixtures/recorded_run/ was cut from a task the real client trained against the coordinator
(scripts/capture_training_run.py): the task as the coordinator sent it, the first batches of
tokens and the order they were read in. Nothing here touches the network or a GPU.

The tests pin the chain that makes a pool's members train identically: the task's settings as the
client reads them, the reading order the seed gives, and the numbers the client's own training
code produces from those batches (on a small seeded model; the real one needs 2 GB of weights).

Run:  python3 -m unittest discover -s tests -v
To record again, see "Checking a change" in docs/TUNING-MODEL-TRAINING.md.
"""

import json
import sys
import unittest
from pathlib import Path

try:  # pragma: no cover - depends on the environment, not on the code
    import numpy as np
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and numpy: {_missing}")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from support import training_replay  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "recorded_run"

# Relative tolerances on the replayed numbers, set from measurements on this fixture.
#
# Noise: the replay is fp32 on the CPU, so builds of torch can differ by rounding only. Measured:
# torch 2.15.0+cpu and 2.14.1+rocm7.2 (on its CPU) give identical numbers; 1, 3 and 8 threads give
# identical losses and update norms within 3e-9.
#
# Signal: the losses and the parameter norms hardly see the optimizer in two steps (a learning
# rate 10% off moves them by 4e-6 and 1e-5; no warmup, by 3e-4 and 6e-4). They guard the forward
# pass, the loss and the batches. The update norms are what see the optimizer: a learning rate 1%
# off moves them by 9e-3, one more warmup step by 9e-2, the embedding projection switched off
# moves the embedding's by 3e-1.
#
# So each tolerance is about 10 times under the smallest change it is there to catch and more
# than 1000 times over the noise measured.
RTOL = 1e-5  # losses and parameter norms
UPDATE_RTOL = 1e-3  # how far each tensor moved


def _read(name):
    return json.loads((FIXTURE / name).read_text())


class RecordedTaskSettingsTest(unittest.TestCase):
    """The client reads from the recorded task the settings the run was recorded with."""

    @classmethod
    def setUpClass(cls):
        cls.task, cls.tokens, cls.indices = training_replay.load(FIXTURE)
        cls.recording = _read("recording.json")
        cls.settings = training_replay.task_settings(training_replay.load_client(), cls.task)

    def test_settings_are_the_ones_the_coordinator_sent(self):
        sent = self.task["crossCheck"]
        got = self.settings
        self.assertTrue(got["cohort"])
        self.assertEqual(got["seed"], sent["targetSeed"])
        self.assertEqual(got["steps"], sent["targetLocalSteps"])
        self.assertEqual(got["batch_size"], sent["targetBatchSize"])
        self.assertEqual(got["accum"], sent["targetAccumSteps"])
        self.assertEqual(got["autocast"], sent["targetAutocast"])
        self.assertEqual(got["optimizer"], sent["targetOptimizer"])
        self.assertEqual(got["lr"], sent["targetLr"])
        self.assertTrue(got["lr_from_server"])
        self.assertEqual(got["warmup"], sent["targetWarmupSteps"])
        self.assertTrue(got["warmup_from_server"])

    def test_settings_are_the_ones_the_run_reported(self):
        # What the real run put in the header of the delta it was about to upload.
        used = self.recording["delta_meta"]
        got = self.settings
        self.assertTrue(used["crossCheckUsed"])
        self.assertEqual(got["seed"], used["actualSeed"])
        self.assertEqual(got["steps"], used["actualSteps"])
        self.assertEqual(got["steps"], self.recording["micro_steps"])
        self.assertEqual(got["batch_size"], used["actualBatchSize"])
        self.assertEqual(got["accum"], used["accum"])
        self.assertEqual(-(-got["steps"] // got["accum"]), used["optimizerSteps"])
        self.assertEqual(used["optimizerSteps"], self.recording["optimizer_steps"])
        self.assertEqual(self.recording["dataset"]["slot"], got["seed"])
        self.assertEqual(used["deltaSchema"], "embproj1" if got["emb_shared"] < 1.0 else "plain")

    def test_settings_are_the_recorded_values(self):
        self.assertEqual(self.settings, _read("expected.json")["settings"])

    def test_batches_have_the_task_s_batch_size(self):
        steps = self.recording["fixture"]["micro_steps"]
        self.assertEqual(
            self.tokens.shape, (steps, self.settings["batch_size"], self.recording["fixture"]["tokens_per_window"] + 1)
        )
        self.assertEqual(self.indices.shape, (steps, self.settings["batch_size"]))


class RecordedWindowOrderTest(unittest.TestCase):
    """The seed alone gives the order the windows were read in."""

    @classmethod
    def setUpClass(cls):
        cls.client = training_replay.load_client()
        _task, _tokens, cls.indices = training_replay.load(FIXTURE)
        cls.dataset = _read("recording.json")["dataset"]

    def _dataset(self):
        ds = object.__new__(self.client.dataset.StreamingShardDataset)  # no download: only what the order needs
        ds.n = self.dataset["windows"]
        ds.slot = self.dataset["slot"]
        ds._perm = None
        return ds

    def test_order_is_reproduced_from_the_seed(self):
        ds = self._dataset()
        bs = self.indices.shape[1]
        got = np.stack([ds._cohort_windows(k * bs, bs) for k in range(self.indices.shape[0])])
        self.assertEqual(got.tolist(), self.indices.tolist())

    def test_no_window_is_read_twice(self):
        flat = self.indices.reshape(-1).tolist()
        self.assertEqual(len(set(flat)), len(flat))
        self.assertTrue(all(0 <= i < self.dataset["windows"] for i in flat))

    def test_another_seed_gives_another_order(self):
        ds = self._dataset()
        ds.slot += 1
        bs = self.indices.shape[1]
        self.assertNotEqual(ds._cohort_windows(0, bs).tolist(), self.indices[0].tolist())


class RecordedReplayTest(unittest.TestCase):
    """The client's training code gives the recorded numbers on the recorded batches."""

    @classmethod
    def setUpClass(cls):
        cls.expected = _read("expected.json")
        cls.got = training_replay.replay(FIXTURE)

    def _close(self, got, want, what, rtol=RTOL):
        self.assertLessEqual(
            abs(got - want),
            rtol * abs(want),
            f"{what}: {got!r} instead of {want!r} (torch {torch.__version__}, recorded with {self.expected['torch']})",
        )

    def test_losses(self):
        self.assertEqual(len(self.got["losses"]), len(self.expected["losses"]))
        for k, (got, want) in enumerate(zip(self.got["losses"], self.expected["losses"])):
            self._close(got, want, f"loss of micro-step {k + 1}")

    def test_optimizer_steps(self):
        self.assertEqual(self.got["optimizer_steps"], self.expected["optimizer_steps"])
        self.assertEqual(self.got["optimizer_steps"], len(self.got["losses"]) // self.got["settings"]["accum"])

    def test_parameter_norms(self):
        self.assertEqual(sorted(self.got["norms"]), sorted(self.expected["norms"]))
        for name, want in self.expected["norms"].items():
            self._close(self.got["norms"][name], want, f"norm of {name}")

    def test_update_norms(self):
        self.assertEqual(sorted(self.got["update_norms"]), sorted(self.expected["update_norms"]))
        for name, want in self.expected["update_norms"].items():
            self.assertGreater(want, 0.0, name)
            self._close(self.got["update_norms"][name], want, f"update of {name}", UPDATE_RTOL)

    def test_same_model_as_recorded(self):
        self.assertEqual(self.got["model"], self.expected["model"])

    def test_replay_is_deterministic(self):
        again = training_replay.replay(FIXTURE)
        self.assertEqual(again["losses"], self.got["losses"])
        self.assertEqual(again["norms"], self.got["norms"])
        self.assertEqual(again["update_norms"], self.got["update_norms"])


if __name__ == "__main__":
    unittest.main()
