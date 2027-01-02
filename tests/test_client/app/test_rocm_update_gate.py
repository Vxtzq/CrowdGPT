"""CROWDGPT_ROCM_AUTOUPDATE is deprecated and no longer blocks updates by itself.

Up to 4.23 the update check returned at once on ROCm unless CROWDGPT_ROCM_AUTOUPDATE=1, which only
the Docker images set, so installs made with install.sh never updated. Now the backend never matters:
CROWDGPT_NO_UPDATE=1 turns updates off, CROWDGPT_ROCM_AUTOUPDATE=0 is read as the same toggle on a ROCm
build of PyTorch only, and any value of CROWDGPT_ROCM_AUTOUPDATE logs one deprecation warning.

Reuses the stubbed client from support.stub_client: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import os
import threading
import unittest
from unittest import mock

from support.stub_client import client

ROCM = "7.2.53211"


class UpdateEnvTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ); env.start(); self.addCleanup(env.stop)
        os.environ.pop("CROWDGPT_ROCM_AUTOUPDATE", None)
        os.environ.pop("CROWDGPT_NO_UPDATE", None)
        warned = mock.patch.object(client.update_policy, "_ROCM_AUTOUPDATE_WARNED", threading.Event())
        warned.start(); self.addCleanup(warned.stop)
        fetch = mock.patch.object(client, "_fetch_remote_version", return_value=(None, None, None))
        self.fetch = fetch.start(); self.addCleanup(fetch.stop)

    def _set(self, **env):
        for key, value in env.items():
            name = f"CROWDGPT_{key}"
            if value is None: os.environ.pop(name, None)
            else: os.environ[name] = value

    def _no_update(self, hip=ROCM, **env):
        """parse_args() under the given env and torch.version.hip: (args.no_update, warnings logged)."""
        self._set(**env)
        with mock.patch.object(client.torch.version, "hip", hip, create=True), \
             mock.patch.object(client.sys, "argv", ["client.py", "--headless"]), \
             mock.patch.object(client.update_policy.log, "warning") as warning:
            no_update = client.arguments.parse_args().no_update
        return no_update, [c.args[0] for c in warning.call_args_list]


class RocmUpdateGate(UpdateEnvTest):
    def test_the_update_check_ignores_the_variable(self):
        for hip in (ROCM, None):
            for value in (None, "0", "1", "yes"):
                with self.subTest(hip=hip, value=value):
                    self._set(ROCM_AUTOUPDATE=value)
                    self.fetch.reset_mock()
                    with mock.patch.object(client.torch.version, "hip", hip, create=True):
                        self.assertFalse(client.check_for_update())   # the stubbed manifest has no release
                    self.assertEqual(self.fetch.call_count, 1)

    def test_ask_mode_announces_a_release_on_rocm_whatever_the_variable(self):
        self.fetch.return_value = ("99.0", "0" * 64, "0" * 64)
        self._set(ROCM_AUTOUPDATE="0")
        events = []
        with mock.patch.object(client.torch.version, "hip", ROCM, create=True), \
             mock.patch.object(client.update_policy, "_UPDATE_PROMPTED", set()):
            self.assertEqual(client.update_policy._offer_update(lambda name, data=None: events.append(name)), "99.0")
        self.assertEqual(events, ["update_available"])

    def test_zero_is_read_as_no_update_on_rocm(self):
        for value in ("0", "false", "FALSE", "no", "off"):
            with self.subTest(value=value):
                self.assertTrue(self._no_update(ROCM, ROCM_AUTOUPDATE=value)[0])

    def test_zero_does_nothing_on_other_backends(self):
        for hip in (None, ""):
            with self.subTest(hip=hip):
                self.assertFalse(self._no_update(hip, ROCM_AUTOUPDATE="0")[0])

    def test_other_values_change_nothing(self):
        for value in (None, "", "1", "yes"):
            with self.subTest(value=value):
                self.assertFalse(self._no_update(ROCM_AUTOUPDATE=value)[0])

    def test_no_update_one_turns_updates_off(self):
        self.assertTrue(self._no_update(NO_UPDATE="1")[0])
        for value in ("0", ""):
            with self.subTest(value=value):
                self.assertFalse(self._no_update(NO_UPDATE=value)[0])

    def test_no_update_accepts_true_yes_and_on(self):
        for value in ("true", "TRUE", "yes", "on", " 1 "):
            with self.subTest(value=value):
                self.assertTrue(self._no_update(NO_UPDATE=value)[0])
        for value in ("false", "no", "off"):
            with self.subTest(value=value):
                self.assertFalse(self._no_update(NO_UPDATE=value)[0])


class RocmAutoupdateDeprecation(UpdateEnvTest):
    def test_any_value_warns_once(self):
        for value in ("0", "1", "yes"):
            with self.subTest(value=value):
                client.update_policy._ROCM_AUTOUPDATE_WARNED.clear()
                self.assertEqual(self._no_update(ROCM_AUTOUPDATE=value)[1], [client.update_policy.ROCM_AUTOUPDATE_DEPRECATED])
                self.assertEqual(self._no_update(ROCM_AUTOUPDATE=value)[1], [])

    def test_unset_or_empty_does_not_warn(self):
        for value in (None, ""):
            with self.subTest(value=value):
                self.assertEqual(self._no_update(ROCM_AUTOUPDATE=value)[1], [])

    def test_the_message(self):
        self.assertIn("To disable automated updates, use CROWDGPT_NO_UPDATE=1 instead. "
                      "Auto-updates for ROCm is now supported by default.", client.update_policy.ROCM_AUTOUPDATE_DEPRECATED)


if __name__ == "__main__":
    unittest.main()
