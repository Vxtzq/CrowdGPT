"""Cached Hugging Face training weights: cache hits, downloads, SHA-256 gate and lazy .part cleanup.

Covers PRs #190, #197 and #201. Runs the REAL
fetch_weights_from_hf offline: client.py comes from test_coordinator_rejected's stubbed loader
(torch/numpy/requests/webview replaced), every test gets a temporary CHECKPOINT_DIR and synthetic
tiny blobs, and the HEAD identity check, the byte download and the safetensors loader are fakes.

    python -m unittest discover -s tests -p test_weight_cache_status.py -v
"""
import hashlib
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

MODEL_SIZE = 4096          # synthetic tiny weights -- nothing like the real ~1.5 GB blobs
ENGRAM_SIZE = 2048
MODEL_CID = "a" * 64       # stand-in for the X-Linked-Etag sha256 the HEAD check returns
ENGRAM_CID = "b" * 64
MODEL_URL = "https://huggingface.co/offline/resolve/testrev/model_bf16.safetensors"
ENGRAM_URL = "https://huggingface.co/offline/resolve/testrev/engram_bf16.safetensors"
REVISION = "testrev"
DOWNLOAD_BYTE = b"W"


TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))
from support import stub_client as tcr  # noqa: E402  stubbed client.py, nothing live is imported
from support.client_files import module_source  # noqa: E402

CLIENT = tcr.client


# -- offline fixtures ----------------------------------------------------------------------

class Recorder:
    """Collects every emit(kind, payload) the routine makes, in order."""

    def __init__(self):
        self.events = []

    def __call__(self, kind, payload=None):
        self.events.append((kind, payload))

    def logs(self):
        return [p for k, p in self.events if k == "log"]

    def kinds(self, kind):
        return [p for k, p in self.events if k == kind]


def make_md(model_sha="", engram_sha=""):
    """Synthetic task metadata advertising two Hugging Face weight files (offline URLs)."""
    return {"weights": {"source": "huggingface", "revision": REVISION, "files": {
        "model": {"url": MODEL_URL, "size": MODEL_SIZE, "sha256": model_sha},
        "engram": {"url": ENGRAM_URL, "size": ENGRAM_SIZE, "sha256": engram_sha},
    }}}


def blob_path(mod, role, cid, size):
    """The content-addressed cache path the routine itself computes (also mkdirs blobs/)."""
    return mod.weights._weight_blob_path(role, cid, size, REVISION)


def seed_blob(mod, cache_dir, role, cid, size, content):
    p = blob_path(mod, role, cid, size)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


def _check_like_download(payload, expected_sha256, label):
    """The real download checks the hash before the file gets its final name."""
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise RuntimeError(f"Failed to download {label}: SHA-256 mismatch for {label}")


def _run_fetch(mod, cache_dir, md, write_download_bytes=None, rec=None, calls=None, loads=None, heads=None):
    """Call the real fetch_weights_from_hf with every network touch replaced by a fake.

    Returns (iw, ie, recorder, download_calls, load_calls, check_snapshots). ``rec``/``calls``/
    ``loads`` may be supplied by the caller so their contents survive a raised exception.
    ``check_snapshots`` records the url, the cache-dir file set, .part fragments and the
    events emitted so far, captured at the moment of each HEAD-identity check -- i.e. the
    state visible before the cache decision. ``write_download_bytes(dest)`` lets a scenario
    control the fake bytes; the default is DOWNLOAD_BYTE * expected size.
    """
    rec = rec if rec is not None else Recorder()
    calls = calls if calls is not None else []
    loads = loads if loads is not None else []
    snapshots = []
    stop = threading.Event()

    def fake_download(url, dest, emit, stop_evt, expected_size=None, label="file", expected_sha256=None):
        dest = Path(dest)
        calls.append({"url": url, "dest": dest, "expected_size": expected_size, "label": label,
                      "expected_sha256": expected_sha256})
        payload = (write_download_bytes(dest) if write_download_bytes
                   else DOWNLOAD_BYTE * int(expected_size or 0))
        _check_like_download(payload, expected_sha256, label)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return dest

    def fake_head(url):
        snapshots.append({
            "url": url,
            "blob_files": sorted(str(p.relative_to(cache_dir)) for p in cache_dir.rglob("*") if p.is_file()),
            "part_files": [p.name for p in cache_dir.rglob("*.part")],
            "events": list(rec.events),
        })
        return (heads or {MODEL_URL: (MODEL_CID, MODEL_SIZE), ENGRAM_URL: (ENGRAM_CID, ENGRAM_SIZE)}).get(url, (None, None))

    def fake_load(path, expected_numel, label="weights"):
        loads.append({"path": Path(path), "label": label, "expected_numel": expected_numel})
        return object()  # synthetic tiny tensor stand-in; never used for training here

    with ExitStack() as stack:
        stack.enter_context(mock.patch.object(mod.storage, "CHECKPOINT_DIR", cache_dir))
        stack.enter_context(mock.patch.object(mod.config, "ENGRAM_ACTIVE", True))
        stack.enter_context(mock.patch.object(mod.weights, "_hf_head_identity", side_effect=fake_head))
        stack.enter_context(mock.patch.object(mod.download, "_download_file_with_progress", side_effect=fake_download))
        stack.enter_context(mock.patch.object(mod.weights, "_load_safetensors_flat", side_effect=fake_load))
        # Mirror the real call site in training/rounds.py: the "Checking weights on Hugging
        # Face..." line is emitted BEFORE the routine evaluates the cache.
        # test_call_site_logs_the_check_before_fetching pins that order in rounds.py.
        rec("log", "Checking weights on Hugging Face...")
        iw, ie = mod.weights.fetch_weights_from_hf(md, stop, rec)
    return iw, ie, rec, calls, loads, snapshots


class WeightStatusVerification(unittest.TestCase):
    """fetch_weights_from_hf (client.py) -- offline runtime checks."""

    MODULE = CLIENT  # the module whose CHECKPOINT_DIR this class seeds and fetches through

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="verify-cache-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache = self.tmp / "checkpoints"
        self._old = time.time() - 86_400  # seeded mtimes one day in the past
        # keep every fixture (seeding AND the routine) inside the per-test temp cache dir
        patcher = mock.patch.object(self.MODULE.storage, "CHECKPOINT_DIR", self.cache)
        patcher.start()
        self.addCleanup(patcher.stop)

    def old_mtime(self):
        return self._old

    # -- scenario 1: both exact-size blobs cached ------------------------------------------
    def test_both_cached_zero_downloads(self):
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        e = seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        os.utime(m, (self._old, self._old))
        os.utime(e, (self._old, self._old))
        iw, ie, rec, calls, loads, _ = _run_fetch(CLIENT, self.cache, make_md())

        # cache used: no download callback, no download announcement, no UI download state
        self.assertEqual(calls, [], "download callback fired although both blobs were cached")
        self.assertEqual([p for p in rec.kinds("status") if p == "downloading"], [])
        self.assertEqual(rec.kinds("overlay_show"), [])
        self.assertEqual(rec.kinds("overlay_progress"), [])
        self.assertFalse(any(isinstance(p, str) and p.startswith("Downloading") for p in rec.logs()))
        # status messages: cache summary, both reuse lines, then preparing
        self.assertIn("Weight cache: 2/2 hit (100%)", rec.logs())
        reuse = [p for p in rec.logs() if "using cached copy, no download" in p]
        self.assertEqual(len(reuse), 2, rec.logs())
        self.assertTrue(any("model_bf16.safetensors" in p for p in reuse))
        self.assertTrue(any("engram_bf16.safetensors" in p for p in reuse))
        self.assertEqual(rec.kinds("overlay_hide"), [{}])
        self.assertEqual(rec.kinds("status"), ["preparing"])
        # blobs loaded from the cached paths, bytes untouched, mtime bumped (pruning marker)
        self.assertEqual([str(ld["path"]) for ld in loads], [str(m), str(e)])
        self.assertEqual(m.read_bytes(), b"M" * MODEL_SIZE)
        self.assertEqual(e.read_bytes(), b"E" * ENGRAM_SIZE)
        self.assertGreater(m.stat().st_mtime, self._old)
        self.assertGreater(e.stat().st_mtime, self._old)
        self.assertEqual([p.name for p in self.cache.rglob("*.part")], [], "a cache hit created a .part file")
        self.assertTrue(iw is not None and ie is not None)

    # -- scenario 2: one file missing -------------------------------------------------------
    def test_missing_engram_announces_and_downloads_only_engram(self):
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        want = hashlib.sha256(DOWNLOAD_BYTE * ENGRAM_SIZE).hexdigest()
        _, _, rec, calls, loads, _ = _run_fetch(CLIENT, self.cache, make_md(engram_sha=want))
        e = blob_path(CLIENT, "engram", ENGRAM_CID, ENGRAM_SIZE)

        # exactly one announcement, naming only the missing file
        announcements = [p for p in rec.logs() if isinstance(p, str) and p.startswith("Downloading")]
        self.assertEqual(announcements, ["Downloading engram_bf16.safetensors from Hugging Face..."])
        # exactly one download callback, for that file, with the advertised size
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0]["dest"], e)
        self.assertEqual(calls[0]["expected_size"], ENGRAM_SIZE)
        self.assertEqual(calls[0]["url"], ENGRAM_URL)
        # the fake bytes landed, sha check passed, both files loaded
        self.assertEqual(e.read_bytes(), DOWNLOAD_BYTE * ENGRAM_SIZE)
        self.assertEqual([ld["label"] for ld in loads], ["model weights", "engram weights"])
        self.assertEqual(loads[0]["path"], m)
        self.assertEqual(loads[1]["path"], e)
        # the cached file was NOT re-downloaded nor modified
        self.assertEqual(m.read_bytes(), b"M" * MODEL_SIZE)
        # cache summary counts the pre-download state; reuse line only for the hit
        self.assertIn("Weight cache: 1/2 hit (50%)", rec.logs())
        reuse = [p for p in rec.logs() if "using cached copy, no download" in p]
        self.assertEqual(len(reuse), 1)
        self.assertIn("model_bf16.safetensors", reuse[0])
        self.assertEqual(rec.kinds("status"), ["downloading", "preparing"])

    # -- scenario 3: one file present but wrong size ----------------------------------------
    def test_wrong_size_model_replaces_only_model(self):
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"X" * (MODEL_SIZE - 8))
        e = seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        want = hashlib.sha256(DOWNLOAD_BYTE * MODEL_SIZE).hexdigest()
        _, _, rec, calls, loads, _ = _run_fetch(CLIENT, self.cache, make_md(model_sha=want))

        announcements = [p for p in rec.logs() if isinstance(p, str) and p.startswith("Downloading")]
        self.assertEqual(announcements, ["Downloading model_bf16.safetensors from Hugging Face..."])
        self.assertEqual(len(calls), 1, calls)
        self.assertEqual(calls[0]["dest"], m)              # same content-addressed path (cid+size)
        self.assertEqual(calls[0]["expected_size"], MODEL_SIZE)
        self.assertEqual(m.read_bytes(), DOWNLOAD_BYTE * MODEL_SIZE)   # replaced with full size
        self.assertEqual(loads[0]["path"], m)
        # untouched engram still served from cache
        self.assertEqual(e.read_bytes(), b"E" * ENGRAM_SIZE)
        self.assertIn("Weight cache: 1/2 hit (50%)", rec.logs())
        reuse = [p for p in rec.logs() if "using cached copy, no download" in p]
        self.assertEqual([p for p in reuse if "engram_bf16.safetensors" in p], reuse)

    # -- scenario 4: downloaded bytes fail the SHA-256 gate ---------------------------------
    def test_sha_mismatch_discards_download_and_raises(self):
        good = hashlib.sha256(DOWNLOAD_BYTE * ENGRAM_SIZE).hexdigest()
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        rec, calls, loads = Recorder(), [], []

        def write_poison(dest):
            return b"P" * ENGRAM_SIZE      # size gate passes, sha gate must not

        with self.assertRaises(RuntimeError) as ctx:
            _run_fetch(CLIENT, self.cache, make_md(engram_sha=good),
                       write_download_bytes=write_poison, rec=rec, calls=calls, loads=loads)
        self.assertIn("SHA-256 mismatch", str(ctx.exception))
        self.assertIn("engram_bf16.safetensors", str(ctx.exception))
        self.assertEqual(len(calls), 1)                       # engram was fetched
        self.assertEqual(loads, [], "loader ran on bytes that failed verification")
        self.assertFalse(blob_path(CLIENT, "engram", ENGRAM_CID, ENGRAM_SIZE).exists(),
                         "rejected download left a poisoned blob in the cache")
        self.assertEqual(m.read_bytes(), b"M" * MODEL_SIZE)             # cached model untouched
        self.assertFalse(any("Weight cache" in p for p in rec.logs()))
        # the call site catches this RuntimeError -> "Falling back to coordinator weight stream"

    # -- scenario 5: the checking step is neutral before the cache decision -----------------
    def test_checking_step_is_neutral(self):
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        e = seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        seeded = sorted(str(p.relative_to(self.cache)) for p in self.cache.rglob("*") if p.is_file())
        _, _, rec, calls, _, snaps = _run_fetch(CLIENT, self.cache, make_md())

        self.assertEqual(len(snaps), 2, "expected one HEAD-identity check per role")
        for snap in snaps:
            # the check only reads: the blob directory is exactly as seeded, no .part fragments
            self.assertEqual(snap["blob_files"], seeded, "checking created/removed files for " + snap["url"])
            self.assertEqual(snap["part_files"], [])
            # no stateful UI event precedes the cache decision
            stateful = [(k, p) for k, p in snap["events"] if k != "log"]
            self.assertEqual(stateful, [], "checking emitted stateful events: " + str(stateful))
        # and in the all-hit case the whole run never leaves the neutral state
        self.assertEqual(calls, [])
        self.assertEqual(rec.kinds("overlay_show"), [])
        self.assertEqual([p for p in rec.kinds("status") if p == "downloading"], [])
        self.assertEqual(rec.kinds("status"), ["preparing"])

    def test_call_site_logs_the_check_before_fetching(self):
        src = module_source("training/rounds")
        check = src.find("emit('log', \"Checking weights on Hugging Face...\")")
        fetch = src.find("weights.fetch_weights_from_hf(")
        self.assertNotEqual(check, -1, "rounds.py no longer logs the checking step")
        self.assertNotEqual(fetch, -1, "rounds.py no longer calls fetch_weights_from_hf")
        self.assertLess(check, fetch, "the checking line must come before the cache decision")

    # -- scenario 6: lazy *.part cleanup respects an in-flight download (#197/#201) ----------
    def test_part_cleanup_skips_busy_blob(self):
        seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        busy_part = blob_path(CLIENT, "engram", ENGRAM_CID, ENGRAM_SIZE).with_suffix(".safetensors.part")
        busy_part.write_bytes(b"half-download")
        stale_part = blob_path(CLIENT, "model", MODEL_CID, MODEL_SIZE).with_suffix(".safetensors.part")
        stale_part.write_bytes(b"stale")
        os.utime(stale_part, (self.old_mtime(), self.old_mtime()))
        lock = threading.Lock()
        lock.acquire()  # simulate an in-flight download of that blob
        saved = dict(CLIENT.download._DOWNLOAD_LOCKS)
        CLIENT.download._DOWNLOAD_LOCKS[busy_part.with_suffix("")] = lock

        def _restore():
            CLIENT.download._DOWNLOAD_LOCKS.clear()
            CLIENT.download._DOWNLOAD_LOCKS.update(saved)
            lock.release()
        self.addCleanup(_restore)

        _, _, rec, calls, _, _ = _run_fetch(CLIENT, self.cache, make_md())
        self.assertEqual(calls, [])
        self.assertFalse(stale_part.exists(), "stale .part not cleaned up")
        self.assertTrue(busy_part.exists(), "lazy cleanup deleted the .part of a busy blob")

    def test_part_cleanup_keeps_a_recent_partial(self):
        seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        # a stopped prefetch of another revision, kept so it can resume
        recent = self.cache / "hf_weights" / "blobs" / ("model__" + "f" * 64 + "__4096.safetensors.part")
        recent.write_bytes(b"half")
        _run_fetch(CLIENT, self.cache, make_md())
        self.assertTrue(recent.exists(), "cleanup deleted a partial that was written a moment ago")

    # -- a cached blob is checked against the coordinator's hash when its name cannot vouch for it --
    def test_cached_blob_with_another_sha_is_downloaded_again(self):
        good = {"model": hashlib.sha256(DOWNLOAD_BYTE * MODEL_SIZE).hexdigest(),
                "engram": hashlib.sha256(DOWNLOAD_BYTE * ENGRAM_SIZE).hexdigest()}
        # HEAD gave no etag, so the blob is keyed by revision and its name proves nothing
        heads = {MODEL_URL: (None, MODEL_SIZE), ENGRAM_URL: (None, ENGRAM_SIZE)}
        seed_blob(CLIENT, self.cache, "model", None, MODEL_SIZE, b"O" * MODEL_SIZE)
        seed_blob(CLIENT, self.cache, "engram", None, ENGRAM_SIZE, DOWNLOAD_BYTE * ENGRAM_SIZE)
        _, _, rec, calls, loads, _ = _run_fetch(
            CLIENT, self.cache, make_md(model_sha=good["model"], engram_sha=good["engram"]), heads=heads)
        self.assertEqual([c["label"] for c in calls], ["model_bf16.safetensors"])
        self.assertEqual(calls[0]["expected_sha256"], good["model"])
        self.assertEqual(blob_path(CLIENT, "model", None, MODEL_SIZE).read_bytes(), DOWNLOAD_BYTE * MODEL_SIZE)
        self.assertEqual(len(loads), 2)

    def test_bad_cached_blob_of_unknown_size_is_not_loaded(self):
        # Neither the metadata nor HEAD gives a size, so only the 10 MB floor marks a blob as finished.
        # The real download runs here, with only its HTTP GET faked.
        big = 10_000_000 + 4096
        good_bytes = DOWNLOAD_BYTE * big
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        md = make_md(model_sha=good_sha)
        md["weights"]["files"]["model"]["size"] = None
        seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        bad = seed_blob(CLIENT, self.cache, "model", None, None, b"O" * big)
        heads = {MODEL_URL: (None, None), ENGRAM_URL: (ENGRAM_CID, ENGRAM_SIZE)}
        gets, loads = [], []

        def fake_get(url, headers=None, **kw):
            gets.append(url)
            chunks = [good_bytes[i:i + 1024 * 1024] for i in range(0, big, 1024 * 1024)]
            return mock.Mock(status_code=200, headers={"content-length": str(big)},
                             iter_content=lambda chunk_size=None: iter(chunks))

        def fake_load(path, expected_numel, label="weights"):
            loads.append((label, Path(path).read_bytes() == good_bytes))
            return object()

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(CLIENT.config, "ENGRAM_ACTIVE", True))
            stack.enter_context(mock.patch.object(CLIENT.weights, "_hf_head_identity", side_effect=lambda u: heads[u]))
            stack.enter_context(mock.patch.object(CLIENT.weights.requests, "head", side_effect=OSError("offline")))
            stack.enter_context(mock.patch.object(CLIENT.download.requests, "get", side_effect=fake_get))
            stack.enter_context(mock.patch.object(CLIENT.weights, "_load_safetensors_flat", side_effect=fake_load))
            CLIENT.weights.fetch_weights_from_hf(md, threading.Event(), Recorder())

        self.assertEqual(gets, [MODEL_URL])
        self.assertEqual(bad.read_bytes(), good_bytes)
        self.assertIn(("model weights", True), loads)

    def test_download_does_not_return_an_unchecked_file_of_unknown_size(self):
        # The download itself must not trust a big file at the destination when a hash is given.
        dest = self.cache / "blob.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"O" * (10_000_000 + 1))
        good_bytes = DOWNLOAD_BYTE * 1024
        resp = mock.Mock(status_code=200, headers={"content-length": "1024"},
                         iter_content=lambda chunk_size=None: iter([good_bytes]))
        with mock.patch.object(CLIENT.download.requests, "get", return_value=resp) as get:
            CLIENT.download._download_file_with_progress(
                MODEL_URL, dest, lambda *a: None, threading.Event(), expected_size=None, label="model",
                expected_sha256=hashlib.sha256(good_bytes).hexdigest())
        get.assert_called_once()
        self.assertEqual(dest.read_bytes(), good_bytes)

    # -- guard: metadata must advertise Hugging Face weights ---------------------------------
    def test_non_hf_metadata_rejected_before_any_download(self):
        with self.assertRaises(RuntimeError) as ctx:
            _run_fetch(CLIENT, self.cache, {"weights": {"source": "coordinator"}})
        self.assertIn("does not advertise Hugging Face", str(ctx.exception))

    # -- guard: weight URLs must be on the Hugging Face endpoint (https://huggingface.co unless CROWDGPT_MODELDATA_ENDPOINT is set) ---------------------------------
    def test_weight_url_on_another_host_refused_before_any_request(self):
        for bad in ("http://192.168.1.1/admin", "http://huggingface.co/x/resolve/main/model_bf16.safetensors",
                    "https://huggingface.co.evil.example/m", "https://huggingface.co@10.0.0.5/m",
                    "https://huggingface.co:8443/m", "file:///etc/passwd"):
            md = make_md()
            md["weights"]["files"]["model"]["url"] = bad
            calls = []
            with self.subTest(url=bad), self.assertRaises(RuntimeError) as ctx:
                _run_fetch(CLIENT, self.cache, md, calls=calls)
            self.assertIn("not on " + CLIENT.config.MODELDATA_ENDPOINT, str(ctx.exception))
            self.assertEqual(calls, [])

    def test_engram_url_on_another_host_refused_before_any_request(self):
        md = make_md()
        md["weights"]["files"]["engram"]["url"] = "http://10.0.0.5:8080/engram"
        calls = []
        with mock.patch.object(CLIENT.weights, "_hf_head_identity") as head, self.assertRaises(RuntimeError):
            _run_fetch(CLIENT, self.cache, md, calls=calls)
        head.assert_not_called()
        self.assertEqual(calls, [])

    def test_zero_engram_params_skips_engram_even_when_engram_active(self):
        m = seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        md = make_md()
        md["modelSize"] = 2048
        md["engramParams"] = 0
        md["weights"]["files"].pop("engram", None)
        iw, ie, rec, calls, loads, snaps = _run_fetch(CLIENT, self.cache, md)
        self.assertIsNotNone(iw)
        self.assertIsNone(ie)
        self.assertEqual(calls, [])
        self.assertEqual([s["url"] for s in snaps], [MODEL_URL])
        self.assertEqual(loads, [{"path": m, "label": "model weights", "expected_numel": 2048}])
        self.assertIn("Weight cache: 1/1 hit (100%)", rec.logs())

    def test_boolean_sizes_in_metadata_fall_back_to_config_defaults(self):
        seed_blob(CLIENT, self.cache, "model", MODEL_CID, MODEL_SIZE, b"M" * MODEL_SIZE)
        seed_blob(CLIENT, self.cache, "engram", ENGRAM_CID, ENGRAM_SIZE, b"E" * ENGRAM_SIZE)
        md = make_md()
        md["modelSize"] = True
        md["engramParams"] = False
        iw, ie, _, calls, loads, _ = _run_fetch(CLIENT, self.cache, md)
        self.assertIsNotNone(iw)
        self.assertIsNotNone(ie)
        self.assertEqual(calls, [])
        self.assertEqual(
            [ld["expected_numel"] for ld in loads],
            [CLIENT.config.EXPECTED_MODEL_SIZE, CLIENT.config.EXPECTED_ENGRAM_SIZE],
        )

    def _run_prefetch(self, need_engram=None, engram_active=True):
        heads, calls = [], []
        resp = mock.Mock(ok=True)
        resp.json.return_value = {"sha": REVISION}

        def fake_head(url):
            heads.append(url)
            if url.endswith("model_bf16.safetensors"):
                return MODEL_CID, MODEL_SIZE
            return ENGRAM_CID, ENGRAM_SIZE

        def fake_download(url, dest, emit, stop_evt, expected_size=None, label="file", expected_sha256=None):
            calls.append((url, label, expected_size))
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(DOWNLOAD_BYTE * int(expected_size or 0))
            return Path(dest)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"CROWDGPT_PREFETCH": "1"}))
            stack.enter_context(mock.patch.object(CLIENT.storage, "CHECKPOINT_DIR", self.cache))
            stack.enter_context(mock.patch.object(CLIENT.config, "ENGRAM_ACTIVE", engram_active))
            stack.enter_context(mock.patch.object(CLIENT.upload, "_wait_for_upload", return_value=True))
            stack.enter_context(mock.patch.object(CLIENT.weights.requests, "get", return_value=resp))
            stack.enter_context(mock.patch.object(CLIENT.weights, "_hf_head_identity", side_effect=fake_head))
            stack.enter_context(mock.patch.object(CLIENT.download, "_download_file_with_progress", side_effect=fake_download))
            CLIENT.weights.prefetch_latest_hf_weights(
                threading.Event(), lambda *a, **k: None, repo_id="offline/repo", need_engram=need_engram,
            )
        return heads, calls

    def test_prefetch_skips_engram_when_need_engram_is_false(self):
        heads, calls = self._run_prefetch(need_engram=False, engram_active=True)
        self.assertEqual([u.rsplit("/", 1)[-1] for u in heads], ["model_bf16.safetensors"])
        self.assertEqual([c[1] for c in calls], ["model_bf16.safetensors"])

    def test_prefetch_downloads_engram_when_need_engram_is_none_or_true(self):
        for flag in (None, True):
            with self.subTest(need_engram=flag):
                shutil.rmtree(self.cache, ignore_errors=True)
                heads, calls = self._run_prefetch(need_engram=flag, engram_active=True)
                self.assertEqual(
                    [u.rsplit("/", 1)[-1] for u in heads],
                    ["model_bf16.safetensors", "engram_bf16.safetensors"],
                )
                self.assertEqual([c[1] for c in calls], ["model_bf16.safetensors", "engram_bf16.safetensors"])

    def test_prefetch_respects_engram_active_false_even_if_need_engram_true(self):
        heads, calls = self._run_prefetch(need_engram=True, engram_active=False)
        self.assertEqual([u.rsplit("/", 1)[-1] for u in heads], ["model_bf16.safetensors"])
        self.assertEqual([c[1] for c in calls], ["model_bf16.safetensors"])

    def test_rounds_forwards_need_engram_to_prefetch_thread(self):
        import inspect
        src = inspect.getsource(CLIENT.rounds.run_single_round_wrapper)
        self.assertIn("prefetch_engram = bool(config.ENGRAM_ACTIVE and task_fetch._expected_weight_params(md)[1] > 0)", src)
        self.assertIn('kwargs={"need_engram": prefetch_engram}', src)


class HfEndpointTest(unittest.TestCase):
    """CROWDGPT_MODELDATA_ENDPOINT is used only as `http(s)://host[:port]`; anything else is ignored with one warning at start-up."""
    DEFAULT = "https://huggingface.co"

    def test_valid_origins_are_used_without_a_warning(self):
        for raw, want in (("https://hf-mirror.com", "https://hf-mirror.com"), ("https://hf-mirror.com/", "https://hf-mirror.com"),
                          ("http://127.0.0.1:8080", "http://127.0.0.1:8080"), (" http://localhost:9 ", "http://localhost:9"),
                          ("https://[::1]:8443/", "https://[::1]:8443"), ("https://huggingface.co", self.DEFAULT)):
            with self.subTest(raw):
                self.assertEqual(CLIENT.config._parse_modeldata_endpoint(raw), (want, None))

    def test_unset_or_blank_is_the_default_without_a_warning(self):
        for raw in (None, "", "   "):
            with self.subTest(raw):
                self.assertEqual(CLIENT.config._parse_modeldata_endpoint(raw), (self.DEFAULT, None))

    def test_anything_else_is_the_default_with_a_warning(self):
        for raw in ("hf-mirror.com", "localhost:8080", "//hf-mirror.com", "ftp://hf-mirror.com", "https://", "https:///x",
                    "https://hf-mirror.com/some/path", "https://user:pw@hf-mirror.com", "https://user@hf-mirror.com",
                    "https://hf-mirror.com?x=1", "https://hf-mirror.com/?x=1", "https://hf-mirror.com#frag", "https://hf-mirror.com:notaport",
                    "https://hf-mirror.com:99999", "file:///etc/passwd"):
            with self.subTest(raw):
                value, warning = CLIENT.config._parse_modeldata_endpoint(raw)
                self.assertEqual(value, self.DEFAULT)
                self.assertIn("CROWDGPT_MODELDATA_ENDPOINT", warning)
                self.assertIn(self.DEFAULT, warning)

    def _import_config(self, **env):
        """crowdgpt.client.core.config in a fresh interpreter: (CROWDGPT_MODELDATA_ENDPOINT, MODELDATA_ENDPOINT_WARNING, what it printed)."""
        import json, subprocess
        base = {k: v for k, v in os.environ.items() if k != "CROWDGPT_MODELDATA_ENDPOINT"}
        code = ("import json, crowdgpt.client.core.config as c; print(json.dumps([c.MODELDATA_ENDPOINT, c.MODELDATA_ENDPOINT_WARNING]))")
        r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1]);" + code, str(tcr.REPO)],
                           env={**base, **env}, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stderr, "", "importing config must log nothing")
        return (*json.loads(r.stdout), r.stdout)

    def test_importing_config_reads_the_environment_and_logs_nothing(self):
        self.assertEqual(self._import_config()[:2], (self.DEFAULT, None))
        self.assertEqual(self._import_config(CROWDGPT_MODELDATA_ENDPOINT="https://hf-mirror.com/")[:2], ("https://hf-mirror.com", None))
        value, warning, _ = self._import_config(CROWDGPT_MODELDATA_ENDPOINT="hf-mirror.com")
        self.assertEqual(value, self.DEFAULT); self.assertIn("hf-mirror.com", warning)
        # Hugging Face's own variable, set for other tools, changes nothing here.
        self.assertEqual(self._import_config(HF_ENDPOINT="https://hf-mirror.com")[:2], (self.DEFAULT, None))

    def test_start_up_logs_the_warning_once_and_only_when_there_is_one(self):
        with mock.patch.object(CLIENT.config, "MODELDATA_ENDPOINT_WARNING", "CROWDGPT_MODELDATA_ENDPOINT='x' is not an origin"):
            with self.assertLogs("client", "WARNING") as logs: CLIENT.cli._warn_about_config()
        self.assertEqual([r.getMessage() for r in logs.records], ["CROWDGPT_MODELDATA_ENDPOINT='x' is not an origin"])
        with mock.patch.object(CLIENT.config, "MODELDATA_ENDPOINT_WARNING", None):
            with self.assertNoLogs("client", "WARNING"): CLIENT.cli._warn_about_config()

    def test_weight_urls_on_the_hf_endpoint_are_accepted_next_to_huggingface(self):
        mirror = "https://hf-mirror.com"
        with mock.patch.object(CLIENT.config, "MODELDATA_ENDPOINT", mirror):
            for ok in (mirror + "/Vxtzq/m/resolve/r/model_bf16.safetensors", "https://hf-mirror.com:443/x", MODEL_URL):
                with self.subTest(ok): self.assertEqual(CLIENT.weights._require_hf_url(ok, "model"), ok)
            for bad in ("http://hf-mirror.com/x", "https://hf-mirror.com.evil.example/x", "https://hf-mirror.com@10.0.0.5/x",
                        "https://hf-mirror.com:8443/x", "hf-mirror.com/x", "/Vxtzq/m/resolve/r/model_bf16.safetensors", "http://10.0.0.5/x"):
                with self.subTest(bad), self.assertRaises(RuntimeError) as ctx: CLIENT.weights._require_hf_url(bad, "model")
            self.assertIn("not on https://huggingface.co or " + mirror, str(ctx.exception))

    def test_without_hf_endpoint_only_huggingface_is_accepted_and_the_message_is_unchanged(self):
        with mock.patch.object(CLIENT.config, "MODELDATA_ENDPOINT", self.DEFAULT):
            self.assertEqual(CLIENT.weights._require_hf_url(MODEL_URL, "model"), MODEL_URL)
            with self.assertRaises(RuntimeError) as ctx: CLIENT.weights._require_hf_url("https://hf-mirror.com/x", "model")
            self.assertEqual(str(ctx.exception), "model: weight URL is not on https://huggingface.co, refused: https://hf-mirror.com/x")

    def test_a_relative_url_cannot_pass_with_an_invalid_endpoint(self):
        # hf-mirror.com without a scheme falls back to the default, so a scheme-less URL is still refused
        endpoint, _ = CLIENT.config._parse_modeldata_endpoint("hf-mirror.com")
        with mock.patch.object(CLIENT.config, "MODELDATA_ENDPOINT", endpoint), self.assertRaises(RuntimeError):
            CLIENT.weights._require_hf_url("hf-mirror.com/Vxtzq/m/resolve/r/model_bf16.safetensors", "model")


class WeightHashAlwaysChecked(unittest.TestCase):
    """A new weight download is always checked against a SHA-256, even when the task names none (#171)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="verify-sha-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache = self.tmp / "checkpoints"
        patcher = mock.patch.object(CLIENT.storage, "CHECKPOINT_DIR", self.cache)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.good = {"model": hashlib.sha256(DOWNLOAD_BYTE * MODEL_SIZE).hexdigest(),
                     "engram": hashlib.sha256(DOWNLOAD_BYTE * ENGRAM_SIZE).hexdigest()}

    def test_without_a_published_sha_the_download_is_checked_against_the_hf_etag(self):
        heads = {MODEL_URL: (self.good["model"], MODEL_SIZE), ENGRAM_URL: (self.good["engram"], ENGRAM_SIZE)}
        _, _, _, calls, loads, _ = _run_fetch(CLIENT, self.cache, make_md(), heads=heads)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(loads), 2)

    def test_without_a_published_sha_a_bad_download_is_refused(self):
        heads = {MODEL_URL: (self.good["model"], MODEL_SIZE), ENGRAM_URL: (self.good["engram"], ENGRAM_SIZE)}
        calls, loads = [], []
        with self.assertRaises(RuntimeError) as ctx:
            _run_fetch(CLIENT, self.cache, make_md(), heads=heads, calls=calls, loads=loads,
                       write_download_bytes=lambda dest: b"P" * (MODEL_SIZE if "model" in dest.name else ENGRAM_SIZE))
        self.assertIn("SHA-256 mismatch", str(ctx.exception))
        self.assertEqual(loads, [])
        self.assertFalse(blob_path(CLIENT, "model", self.good["model"], MODEL_SIZE).exists())

    def test_with_no_hash_at_all_nothing_is_downloaded(self):
        heads = {MODEL_URL: (None, MODEL_SIZE), ENGRAM_URL: (None, ENGRAM_SIZE)}
        calls = []
        with self.assertRaises(RuntimeError) as ctx:
            _run_fetch(CLIENT, self.cache, make_md(), heads=heads, calls=calls)
        self.assertIn("no SHA-256", str(ctx.exception))
        self.assertEqual(calls, [])

    def test_an_etag_that_is_not_a_sha256_does_not_count(self):
        heads = {MODEL_URL: ("0123456789" * 4, MODEL_SIZE), ENGRAM_URL: ("0123456789" * 4, ENGRAM_SIZE)}
        calls = []
        with self.assertRaises(RuntimeError):
            _run_fetch(CLIENT, self.cache, make_md(), heads=heads, calls=calls)
        self.assertEqual(calls, [])

    def test_the_published_sha_still_wins(self):
        heads = {MODEL_URL: ("c" * 64, MODEL_SIZE), ENGRAM_URL: ("d" * 64, ENGRAM_SIZE)}
        _, _, _, calls, loads, _ = _run_fetch(
            CLIENT, self.cache, make_md(model_sha=self.good["model"], engram_sha=self.good["engram"]), heads=heads)
        self.assertEqual((len(calls), len(loads)), (2, 2))

    def _prefetch(self, heads, write=None):
        calls = []
        resp = mock.Mock(ok=True)
        resp.json.return_value = {"sha": REVISION}

        def fake_download(url, dest, emit, stop_evt, expected_size=None, label="file", expected_sha256=None):
            calls.append(label)
            payload = write(label) if write else DOWNLOAD_BYTE * int(expected_size or 0)
            _check_like_download(payload, expected_sha256, label)
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(payload)
            return Path(dest)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {"CROWDGPT_PREFETCH": "1"}))
            stack.enter_context(mock.patch.object(CLIENT.config, "ENGRAM_ACTIVE", True))
            stack.enter_context(mock.patch.object(CLIENT.upload, "_wait_for_upload", return_value=True))
            stack.enter_context(mock.patch.object(CLIENT.weights.requests, "get", return_value=resp))
            stack.enter_context(mock.patch.object(CLIENT.weights, "_hf_head_identity",
                                                  side_effect=lambda url: heads["model" if "model_bf16" in url else "engram"]))
            stack.enter_context(mock.patch.object(CLIENT.download, "_download_file_with_progress", side_effect=fake_download))
            CLIENT.weights.prefetch_latest_hf_weights(se=None, emit=None, need_engram=True)
        return calls

    def test_prefetch_keeps_a_file_only_when_it_matches_its_etag(self):
        heads = {"model": (self.good["model"], MODEL_SIZE), "engram": (self.good["engram"], ENGRAM_SIZE)}
        calls = self._prefetch(heads, write=lambda label: DOWNLOAD_BYTE * MODEL_SIZE if "model" in label else b"P" * ENGRAM_SIZE)
        self.assertEqual(len(calls), 2)
        self.assertTrue(blob_path(CLIENT, "model", self.good["model"], MODEL_SIZE).exists())
        self.assertFalse(blob_path(CLIENT, "engram", self.good["engram"], ENGRAM_SIZE).exists(),
                         "a prefetched file that fails its hash would count as cached for the next task")

    def test_prefetch_without_an_etag_downloads_nothing(self):
        calls = self._prefetch({"model": (None, MODEL_SIZE), "engram": (None, ENGRAM_SIZE)})
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)