"""A ROCm build of PyTorch no longer stops the client from updating.

Up to 4.23 the update check returned at once on ROCm unless CROWDGPT_ROCM_AUTOUPDATE=1, which only
the Docker images set, so installs made with install.sh never updated. Now CROWDGPT_ROCM_AUTOUPDATE=0
is an opt-out and nothing else about the backend matters.

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import os
import unittest
from unittest import mock

from test_coordinator_rejected import client


class RocmUpdateGate(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ); env.start(); self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_ROCM_AUTOUPDATE", None)
        fetch = mock.patch.object(client, "_fetch_remote_version", return_value=(None, None, None))
        self.fetch = fetch.start(); self.addCleanup(fetch.stop)

    def _on(self, hip, value=None):
        """The update check with torch.version.hip and the variable as given: (blocked, manifest requests made)."""
        if value is None: os.environ.pop("CROWDGPT_ROCM_AUTOUPDATE", None)
        else: os.environ["CROWDGPT_ROCM_AUTOUPDATE"] = value
        self.fetch.reset_mock()
        with mock.patch.object(client.torch.version, "hip", hip, create=True):
            blocked = client._update_blocked()
            self.assertFalse(client.check_for_update())          # the stubbed manifest has no release
            return blocked, self.fetch.call_count

    def test_a_rocm_build_checks_for_updates_without_any_variable(self):
        self.assertEqual(self._on("7.2.53211"), (False, 1))

    def test_zero_keeps_a_rocm_install_on_its_version(self):
        self.assertEqual(self._on("7.2.53211", "0"), (True, 0))

    def test_one_and_other_values_let_it_update(self):
        for value in ("1", "", "yes"):
            with self.subTest(value=value):
                self.assertEqual(self._on("7.2.53211", value), (False, 1))

    def test_the_variable_means_nothing_on_other_backends(self):
        for hip in (None, ""):
            for value in (None, "0", "1"):
                with self.subTest(hip=hip, value=value):
                    self.assertEqual(self._on(hip, value), (False, 1))

    def test_ask_mode_announces_a_release_on_rocm_and_zero_silences_it(self):
        self.fetch.return_value = ("99.0", "0" * 64, "0" * 64)
        events = []
        with mock.patch.object(client.torch.version, "hip", "7.2.53211", create=True), \
             mock.patch.object(client, "_UPDATE_PROMPTED", set()):
            self.assertEqual(client._offer_update(lambda name, data=None: events.append(name)), "99.0")
            os.environ["CROWDGPT_ROCM_AUTOUPDATE"] = "0"
            self.assertIsNone(client._offer_update(lambda name, data=None: events.append(name)))
        self.assertEqual(events, ["update_available"])


if __name__ == "__main__":
    unittest.main()
