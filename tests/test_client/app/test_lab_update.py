"""SENECA trust, offline fallback, interruption and bridge checks with throwaway keys."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest import mock
import zipfile

from support import release_signing as signing
from support.stub_client import client
from crowdgpt.client.app import lab_runner as runner, lab_update as update


def kit(name="test", broken=False):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("SENECA-Lab/start.py", f"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
def check_kit(): pass
def request(): pass
def upload(): pass
def invoke(): pass
DATA_URL = FOLDER = {name!r}
""")
        archive.writestr("SENECA-Lab/desktop.py",
                         "def main(*a): raise RuntimeError('must never run')\ndef event(): pass\n")
        archive.writestr("SENECA-Lab/full_client.py", "" if broken else
                         "def request(): pass\ndef history(): pass\n")
    return data.getvalue()


def descriptor(data, version="9.12", seed=signing.SEED, **extra):
    now = int(time.time())
    fields = dict(channel=update.CHANNEL, version=version, size=len(data),
                  issued=now - 10, expires=now + 3600, sha256=hashlib.sha256(data).hexdigest())
    fields.update(extra)
    signature = signing.sign(seed, update.message(fields))
    return json.dumps({"signed": fields, "signature": signature}).encode()


class LabKeyScope(unittest.TestCase):
    def test_lab_key_is_separate_from_client_release_keys(self):
        public = base64.b64decode(update.LAB_PUBKEY, validate=True)
        self.assertEqual(len(public), 32)
        self.assertNotIn(update.LAB_PUBKEY, client.UPDATE_PUBKEYS)
        self.assertNotIn(update.LAB_PUBKEY, client.UPDATE_PUBKEY_EXPIRES)


class SignedLab(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = kit()
        self.pin = kit("pin")
        digest = hashlib.sha256(self.pin).hexdigest()
        (self.root / (digest + ".zip")).write_bytes(self.pin)
        self.events = []
        self.remote = {}
        for patch in (mock.patch.object(client, "UPDATE_PUBKEYS", (signing.PUBLIC_KEY,)),
                      mock.patch.object(update, "launcher", client),
                      mock.patch.object(runner, "DIGEST", digest),
                      mock.patch.object(runner.urllib.request, "urlopen", side_effect=self.open)):
            self.http = patch.start()
            self.addCleanup(patch.stop)

    def open(self, url, timeout):
        if url not in self.remote:
            raise TimeoutError
        reply = io.BytesIO(self.remote[url])
        reply.geturl = lambda: url
        return reply

    def serve(self, version="9.12", data=None, **extra):
        data = data or self.data
        self.remote = {update.FEED: descriptor(data, version, **extra), update.RELEASE.format(version): data}

    def choose(self, version, fallback=False, check=lambda: None):
        folder = Path(tempfile.mkdtemp(dir=self.root))
        entry = runner.package(folder, self.root, check, self.events.append)
        self.assertEqual(self.events[-1], dict(event="lab_version", version=version, fallback=fallback))
        self.assertTrue(entry.is_file())
        return entry.read_bytes()

    def test_cached_update_becomes_the_new_pin(self):
        self.serve()
        self.choose("9.12")
        self.remote.clear()
        with mock.patch.object(update, "PIN", "9.12"):
            # A different cached ZIP with the same version cannot replace the pin.
            self.assertIn(b"'pin'", self.choose("9.12", True))
            with mock.patch.object(runner, "DIGEST", hashlib.sha256(self.data).hexdigest()):
                self.assertIn(b"'test'", self.choose("9.12", True))

    def test_lab_signer_can_upgrade_the_lab_only(self):
        delegated = signing.public_key(signing.OTHER_SEED)
        self.serve(seed=signing.OTHER_SEED)
        with mock.patch.object(update, "LAB_PUBKEY", delegated):
            self.assertIn(b"'test'", self.choose("9.12"))
            release = signing.manifest_bytes(client, "9.12", {})
            signature = signing.sign(signing.OTHER_SEED, release)
            self.assertFalse(client._verify_manifest(release, signature))
            self.assertEqual(client.UPDATE_PUBKEYS, (signing.PUBLIC_KEY,))
        # A client release removing the delegation invalidates existing cached kits too.
        self.remote.clear()
        self.assertIn(b"'pin'", self.choose(update.PIN, True))

    def test_temporary_signer_is_excluded_even_before_expiry(self):
        temporary = signing.public_key(signing.OTHER_SEED)
        with mock.patch.object(client, "UPDATE_PUBKEYS", (signing.PUBLIC_KEY, temporary)), \
                mock.patch.object(client, "UPDATE_PUBKEY_EXPIRES", {temporary: None}):
            self.assertNotIn(temporary, update.trusted_keys())
            self.serve(seed=signing.OTHER_SEED)
            self.choose(update.PIN, True)
            with mock.patch.object(update, "LAB_PUBKEY", temporary):
                self.assertEqual(update.trusted_keys(), (signing.PUBLIC_KEY,))
        with mock.patch.object(client, "UPDATE_PUBKEYS", ()):
            self.assertEqual(update.trusted_keys(), ())

    def test_signed_upgrade_then_offline_and_reuse(self):
        self.serve()
        first = self.choose("9.12")
        self.assertIn(b"'test'", first)
        self.assertEqual(self.http.call_count, 2)
        self.assertEqual(self.choose("9.12"), first)
        self.assertEqual(self.http.call_count, 3)
        self.remote.clear()
        with mock.patch.object(update.time, "time", return_value=time.time() + 100000):
            self.assertEqual(self.choose("9.12", True), first)
        with mock.patch.object(client, "UPDATE_PUBKEYS", (signing.public_key(signing.OTHER_SEED),)):
            self.assertIn(b"'pin'", self.choose(update.PIN, True))

    def test_expired_future_wrong_protocol_invalid_and_unsigned(self):
        now = int(time.time())
        for fields in (dict(expires=now - 1), dict(issued=now + 500), dict(expires=now + 99*86400),
                       dict(size=True), dict(size=update.MAX_PACKAGE + 1), dict(channel="other"),
                       dict(version="4.9"), dict(version=update.PIN), dict(version="4.011"),
                       dict(version="../9.12"), dict(seed=signing.OTHER_SEED),
                       dict(url="https://example.invalid/")):
            with self.subTest(fields=fields):
                self.serve(**fields)
                self.choose(update.PIN, True)
        for raw in (b"{}", b"x"*4097, descriptor(self.data).replace(b"9.12", b"9.13")):
            self.remote[update.FEED] = raw
            self.choose(update.PIN, True)
        self.assertTrue(all(c.args == (update.FEED,) for c in self.http.call_args_list))

    def test_rollback_and_replaced_version(self):
        self.serve("9.20")
        first = self.choose("9.20")
        for version in ("9.12", "9.20"):
            self.serve(version, kit("changed"))
            self.assertEqual(self.choose("9.20", True), first)
        self.assertEqual(self.http.call_count, 4)

    def test_failed_upgrade_does_not_replace_working_copy(self):
        self.serve()
        first = self.choose("9.12")
        for corrupt in (self.data[:-1], self.data + b"X", b"!" + self.data[1:]):
            self.serve("9.13")
            self.remote[update.RELEASE.format("9.13")] = corrupt
            self.assertEqual(self.choose("9.12", True), first)
        for bad in (b"not a zip", kit("bad", broken=True)):
            self.serve("9.13", bad)
            self.assertEqual(self.choose("9.12", True), first)
        self.remote.clear()
        self.assertEqual(self.choose("9.12", True), first)

    def test_previous_cache_and_repair(self):
        for version in ("9.12", "9.13", "9.14"):
            self.serve(version, kit(version))
            self.choose(version)
        db = sqlite3.connect(self.root / "desktop-v1.sqlite3")
        self.addCleanup(db.close)
        with db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM kits").fetchone()[0], 2)
            db.execute("UPDATE kits SET payload=? WHERE number=(SELECT MAX(number) FROM kits)", (self.pin,))
        online = self.remote
        self.remote = {}
        self.assertIn(b"'9.13'", self.choose("9.13", True))
        self.remote = online
        self.assertIn(b"'9.14'", self.choose("9.14"))

    def test_cached_manifest_rechecked_and_invalid_pin_never_runs(self):
        self.serve()
        self.choose("9.12")
        db = sqlite3.connect(self.root / "desktop-v1.sqlite3")
        self.addCleanup(db.close)
        with db:
            db.execute("UPDATE kits SET descriptor=?", (descriptor(self.data, seed=signing.OTHER_SEED),))
        self.remote.clear()
        self.choose(update.PIN, True)
        (self.root / (runner.DIGEST + ".zip")).write_bytes(self.data)
        self.remote[runner.URL] = self.data
        with self.assertRaises(ValueError):
            self.choose(update.PIN, True)

    def test_cancel_during_probe_and_fetch(self):
        self.serve()
        with mock.patch.object(runner, "_probe", side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.choose("9.12")
        with self.assertRaises(InterruptedError):
            self.choose("9.12", check=mock.Mock(side_effect=InterruptedError))
        self.assertFalse(self.events)
        self.remote.clear()
        self.choose(update.PIN, True)

    def test_installer_only_caches_pin_and_disabled_channel_never_fetches(self):
        self.serve()
        with mock.patch.object(runner, "_probe") as probe:
            runner.package(self.root, self.root, lambda: None)
            with mock.patch.object(client, "UPDATE_PUBKEY_EXPIRES", {signing.PUBLIC_KEY: None}):
                self.choose(update.PIN)
            probe.assert_not_called()
        self.http.assert_not_called()

    def test_unsigned_child_cannot_set_version_label(self):
        self.assertIsNone(runner.message(b'LAB {"event":"lab_version","version":"9.99"}'))
