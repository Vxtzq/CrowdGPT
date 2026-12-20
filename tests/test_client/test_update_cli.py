"""`--update` CLI, its quiet output, the headless 426 update check and the argument/dispatch wiring.

    python -m unittest discover -s tests -p test_update_cli.py -v
"""
import argparse
import io
import logging
import unittest
from unittest import mock

from support.stub_client import REPO, _Events, client


class UpdateCliTest(unittest.TestCase):
    def test_parse_args_accepts_update(self):
        with mock.patch("sys.argv", ["client.py", "--update"]):
            self.assertIs(client.arguments.parse_args().update, True)

    def test_main_checks_debug_before_update_dispatch(self):
        src = (REPO / "crowdgpt" / "client" / "app" / "cli.py").read_text(encoding="utf-8")
        main = src[src.index("def main():"):]
        self.assertLess(main.index("if args.debug:"), main.index("if args.update:"))
        self.assertLess(main.index("if args.update:"), main.index("if args.profile_log:"))
        self.assertLess(main.index("if args.update:"), main.index("if args.doctor:"))
        self.assertLess(main.index("if args.repair:"), main.index("if args.update:"))

    def test_update_cli_up_to_date(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(client, "_newer_release_full", return_value=(None, None, "", "")):
            rc = client.update_policy.run_update_cli(out, err)
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue().strip(), f"CrowdGPT {client.CLIENT_VERSION} is up to date.")
        self.assertEqual(err.getvalue(), "")

    def test_update_cli_installs_and_prints_transition(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(client, "_newer_release_full",
                               return_value=("9.9", ("CODE", "HTML"), "", "")), \
             mock.patch.object(client, "_apply_update", return_value=True) as apply:
            rc = client.update_policy.run_update_cli(out, err)
        self.assertEqual(rc, 0)
        apply.assert_called_once_with(("CODE", "HTML"))
        self.assertEqual(
            out.getvalue().strip(),
            f"Updated CrowdGPT {client.CLIENT_VERSION} -> 9.9. Restart any running CrowdGPT window to use it.")
        self.assertEqual(err.getvalue(), "")

    def test_update_cli_reports_refusal_network_and_apply_failure(self):
        with self.subTest("refused manifest"):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=(None, None, "refused", "manifest signature did not verify")):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(rc, 1)
            self.assertEqual(err.getvalue().strip(), "Update refused: manifest signature did not verify")
            self.assertEqual(out.getvalue(), "")

        with self.subTest("network failure"):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=(None, None, "network", "offline")):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(rc, 1)
            self.assertEqual(err.getvalue().strip(), "Update check failed: offline")
            self.assertEqual(out.getvalue(), "")

        with self.subTest("apply failure"):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=("9.9", ("CODE", "HTML"), "", "")), \
                 mock.patch.object(client, "_apply_update", return_value=False), \
                 mock.patch.object(client, "_update_last_error",
                                   return_value=("refused", "could not write update files")):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(rc, 1)
            self.assertEqual(err.getvalue().strip(), "Update refused: could not write update files")
            self.assertEqual(out.getvalue(), "")

        with self.subTest("apply failure fallback reason"):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(client, "_newer_release_full",
                                   return_value=("9.9", ("CODE", "HTML"), "", "")), \
                 mock.patch.object(client, "_apply_update", return_value=False), \
                 mock.patch.object(client, "_update_last_error", return_value=("none", "")):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(rc, 1)
            self.assertEqual(err.getvalue().strip(), "Update refused: could not write update files")
            self.assertEqual(out.getvalue(), "")

    def test_update_cli_ignores_saved_policy(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(client.update_policy, "_update_mode",
                               side_effect=AssertionError("must not read saved policy")) as mode, \
             mock.patch.object(client, "_newer_release_full", return_value=(None, None, "", "")):
            rc = client.update_policy.run_update_cli(out, err)
        self.assertEqual(rc, 0)
        mode.assert_not_called()

    def test_update_cli_ignores_no_update_env_and_dev_mode(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(client.os.environ, {"CROWDGPT_NO_UPDATE": "1", "CROWDGPT_UPDATE_POLICY": "off"}), \
             mock.patch.object(client.package_state, "STATE", "dev"), \
             mock.patch.object(client.update_policy, "_update_mode",
                               side_effect=AssertionError("must not read saved policy")), \
             mock.patch.object(client, "_newer_release_full", return_value=("9.9", ("CODE", "HTML"), "", "")), \
             mock.patch.object(client, "_apply_update", return_value=True) as apply:
            rc = client.update_policy.run_update_cli(out, err)
        self.assertEqual(rc, 0)
        apply.assert_called_once_with(("CODE", "HTML"))
        self.assertIn(f"Updated CrowdGPT {client.CLIENT_VERSION} -> 9.9.", out.getvalue())

    def test_update_cli_suppresses_duplicate_helper_logs(self):
        class _Capture(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(record)

        handler = _Capture()
        out, err = io.StringIO(), io.StringIO()

        def failing_check():
            client.log.warning("Update refused: %s", "manifest signature did not verify")
            return None, None, "refused", "manifest signature did not verify"

        old_level = client.log.level
        root = logging.getLogger()
        old_root = root.level
        client.log.addHandler(handler)
        try:
            client.log.setLevel(logging.NOTSET)
            root.setLevel(logging.WARNING)
            with mock.patch.object(client, "_newer_release_full", side_effect=failing_check):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(client.log.level, logging.NOTSET)
        finally:
            client.log.removeHandler(handler)
            root.setLevel(old_root)
            client.log.setLevel(old_level)
        self.assertEqual(rc, 1)
        self.assertEqual(handler.records, [])
        self.assertEqual(err.getvalue().strip(), "Update refused: manifest signature did not verify")
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(client.log.level, old_level)

    def test_update_cli_keeps_logs_under_debug(self):
        class _Capture(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records = []

            def emit(self, record):
                self.records.append(record)

        handler = _Capture()
        out, err = io.StringIO(), io.StringIO()

        def failing_check():
            client.log.warning("Update refused: %s", "manifest signature did not verify")
            return None, None, "refused", "manifest signature did not verify"

        old_level = client.log.level
        root = logging.getLogger()
        old_root = root.level
        client.log.addHandler(handler)
        try:
            client.log.setLevel(logging.DEBUG)
            root.setLevel(logging.WARNING)
            with mock.patch.object(client, "_newer_release_full", side_effect=failing_check):
                rc = client.update_policy.run_update_cli(out, err)
            self.assertEqual(client.log.level, logging.DEBUG)
        finally:
            client.log.removeHandler(handler)
            root.setLevel(old_root)
            client.log.setLevel(old_level)
        self.assertEqual(rc, 1)
        self.assertEqual([r.getMessage() for r in handler.records],
                         ["Update refused: manifest signature did not verify"])
        self.assertEqual(err.getvalue().strip(), "Update refused: manifest signature did not verify")
        self.assertEqual(out.getvalue(), "")


class Headless426UpdateTest(unittest.TestCase):
    def _run_426(self, no_update):
        emit = _Events()
        args = argparse.Namespace(password=None, token="tok", anon=False, user=None, server="http://x",
                                  backend="cpu", vram_gb=0.0, no_tokenizer=True, dry_run=False, rounds=1,
                                  no_update=no_update)
        rejected = client.errors.CoordinatorRejected("client too old", status=426)
        control = client.run_control.HeadlessRunControl(None)
        with mock.patch.multiple(client.backend_setup, _do_backend_setup=mock.DEFAULT,
                                 _gpu_preflight=mock.MagicMock(return_value=True)), \
             mock.patch.multiple(client.vram_budget, apply_vram_override=mock.DEFAULT), \
             mock.patch.object(client.rounds, "run_single_round_wrapper", side_effect=rejected), \
             mock.patch.object(client.upload, "_join_upload"), \
             mock.patch.object(client.headless.signal, "signal"), \
             mock.patch.object(client.update_policy, "_check_updates_between_rounds") as check:
            rc = client.headless._run_headless(args, emit, control=control)
        return rc, emit, check

    def test_headless_426_runs_update_check_then_exits_7(self):
        rc, emit, check = self._run_426(no_update=False)
        self.assertEqual(rc, 7)
        check.assert_called_once()
        self.assertIs(check.call_args[0][0], emit)
        self.assertFalse(check.call_args[0][1]())

    def test_headless_426_skips_check_with_no_update(self):
        rc, _emit, check = self._run_426(no_update=True)
        self.assertEqual(rc, 7)
        check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
