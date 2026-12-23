"""Atomic private writes in storage._write_private and web_auth._write_private."""

import os
import stat
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from support.stub_client import client

from crowdgpt.client.app import web_auth


class WritePrivateAtomicTest(unittest.TestCase):
    def _targets(self):
        return (
            ("storage", client.storage, client.storage._write_private),
            ("web_auth", web_auth, web_auth._write_private),
        )

    def test_writes_utf8_and_leaves_no_temp_files(self):
        for name, _mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "secret.json"
                fn(path, '{"token": "üñîçødé"}\n')
                self.assertEqual(path.read_text(encoding="utf-8"), '{"token": "üñîçødé"}\n')
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["secret.json"])
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_replaces_existing_file_atomically_with_private_mode(self):
        real_replace = os.replace
        for name, mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "auth_token.json"
                path.write_text("old-secret", encoding="utf-8")
                if os.name != "nt":
                    os.chmod(path, 0o644)
                observed = {}

                def spy_replace(src, dst, observed=observed, path=path):
                    observed["same_dir"] = Path(src).resolve().parent == path.resolve().parent
                    observed["old_intact"] = Path(dst).read_text(encoding="utf-8")
                    observed["new_ready"] = Path(src).read_text(encoding="utf-8")
                    if os.name != "nt":
                        observed["tmp_mode"] = stat.S_IMODE(os.stat(src).st_mode)
                    return real_replace(src, dst)

                with mock.patch.object(mod.os, "replace", side_effect=spy_replace):
                    fn(path, "new-secret")

                self.assertTrue(observed["same_dir"])
                self.assertEqual(observed["old_intact"], "old-secret")
                self.assertEqual(observed["new_ready"], "new-secret")
                if os.name != "nt":
                    self.assertEqual(observed["tmp_mode"], 0o600)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertEqual(path.read_text(encoding="utf-8"), "new-secret")
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["auth_token.json"])

    def test_failure_during_fsync_or_replace_preserves_existing_file_and_cleans_temp(self):
        for name, mod, fn in self._targets():
            for fail_attr in ("fsync", "replace"):
                with self.subTest(impl=name, fail=fail_attr), tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "auth_token.json"
                    path.write_text("original-secret", encoding="utf-8")
                    with (
                        mock.patch.object(mod.os, fail_attr, side_effect=OSError("disk full")),
                        self.assertRaisesRegex(OSError, "disk full"),
                    ):
                        fn(path, "partial-new-secret")
                    self.assertEqual(path.read_text(encoding="utf-8"), "original-secret")
                    self.assertEqual([p.name for p in Path(tmp).iterdir()], ["auth_token.json"])

    def test_failure_in_fdopen_closes_descriptor_and_cleans_temp(self):
        for name, mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "ui_prefs.json"
                path.write_text('{"keep": true}', encoding="utf-8")
                captured = {}

                def fail_fdopen(fd, *args, captured=captured, **kwargs):
                    captured["fd"] = fd
                    raise OSError("fdopen failed")

                with (
                    mock.patch.object(mod.os, "fdopen", side_effect=fail_fdopen),
                    self.assertRaisesRegex(OSError, "fdopen failed"),
                ):
                    fn(path, '{"replace": true}')
                with self.assertRaises(OSError):
                    os.fstat(captured["fd"])
                self.assertEqual(path.read_text(encoding="utf-8"), '{"keep": true}')
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["ui_prefs.json"])

    def test_accepts_str_and_bare_relative_filename(self):
        for name, _mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                orig_cwd = os.getcwd()
                os.chdir(tmp)
                try:
                    fn("bare.json", "relative-ok")
                finally:
                    os.chdir(orig_cwd)
                self.assertEqual((Path(tmp) / "bare.json").read_text(encoding="utf-8"), "relative-ok")
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["bare.json"])

    def test_retries_permission_error_on_windows_until_replace_succeeds(self):
        real_replace = os.replace
        for name, mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "auth_token.json"
                path.write_text("old-token", encoding="utf-8")
                attempts = []

                def flaky_replace(src, dst, attempts=attempts):
                    attempts.append((src, dst))
                    if len(attempts) < 3:
                        raise PermissionError("sharing violation")
                    return real_replace(src, dst)

                fake_os = types.SimpleNamespace(**{**vars(os), "name": "nt", "replace": flaky_replace})
                with mock.patch.object(mod, "os", fake_os), mock.patch.object(mod.time, "sleep") as sleep_mock:
                    fn(path, "new-token")

                self.assertEqual(len(attempts), 3)
                self.assertEqual(sleep_mock.call_args_list, [mock.call(0.05), mock.call(0.1)])
                self.assertEqual(path.read_text(encoding="utf-8"), "new-token")
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["auth_token.json"])

    def test_exhausted_permission_error_on_windows_preserves_target_and_cleans_temp(self):
        for name, mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "auth_token.json"
                path.write_text("keep-token", encoding="utf-8")
                replace_mock = mock.Mock(side_effect=PermissionError("locked"))
                fake_os = types.SimpleNamespace(**{**vars(os), "name": "nt", "replace": replace_mock})
                with (
                    mock.patch.object(mod, "os", fake_os),
                    mock.patch.object(mod.time, "sleep") as sleep_mock,
                    self.assertRaisesRegex(PermissionError, "locked"),
                ):
                    fn(path, "new-token")

                self.assertEqual(replace_mock.call_count, 5)
                delays = [call.args[0] for call in sleep_mock.call_args_list]
                self.assertEqual(len(delays), 4)
                for got, expected in zip(delays, (0.05, 0.1, 0.15, 0.2)):
                    self.assertAlmostEqual(got, expected)
                self.assertEqual(path.read_text(encoding="utf-8"), "keep-token")
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["auth_token.json"])

    def test_does_not_retry_permission_error_on_posix(self):
        for name, mod, fn in self._targets():
            with self.subTest(impl=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "auth_token.json"
                path.write_text("keep-token", encoding="utf-8")
                replace_mock = mock.Mock(side_effect=PermissionError("eacces"))
                fake_os = types.SimpleNamespace(**{**vars(os), "name": "posix", "replace": replace_mock})
                with (
                    mock.patch.object(mod, "os", fake_os),
                    mock.patch.object(mod.time, "sleep") as sleep_mock,
                    self.assertRaisesRegex(PermissionError, "eacces"),
                ):
                    fn(path, "new-token")

                self.assertEqual(replace_mock.call_count, 1)
                sleep_mock.assert_not_called()
                self.assertEqual(path.read_text(encoding="utf-8"), "keep-token")
                self.assertEqual([p.name for p in Path(tmp).iterdir()], ["auth_token.json"])


if __name__ == "__main__":
    unittest.main()
