"""What the volunteer is told while `_ensure_package` fetches the package.

client.py reports every step of the fetch to one hook, `_package_progress`. The hook prints plain
lines on the terminal and feeds the update screen: a page served on the web UI's address (--web),
or shown in the application window (desktop; see test_update_screen_window.py). These tests put a
fake signed release behind `requests.get`, as test_package_fetch.py does, and check:

  - a start that finds its package reports nothing and starts nothing;
  - the events of a fetch, of a retry and of giving up, and the lines printed for them;
  - that the screen's status says the step, the counts and the version, and never a path or an
    error text;
  - the status server: what it serves, what it refuses, that it follows the fetch, frees its port
    when the fetch ends, and never stops the fetch when the port is taken;
  - how the run mode, host and port are read from the command line without the package;
  - the page's languages: the same keys and placeholders in the five languages of the dashboard,
    the language chosen from the browser's, and every message the status carries translated
    (the page's own script is run with `node`, against a small stand-in for the document).

Standard library only; loopback only, on a port chosen by the system. client.py is loaded through
the stubbed loader in support.
"""

import hashlib
import io
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support import stub_client as tcr
from support.client_files import REPO
from support.release_signing import PUBLIC_KEY, kept_version, release_files, signed_release

client = tcr.client

DELAYS = (1, 2)
pause = time.sleep  # the real one: the tests replace time.sleep, which client.py shares
STATUS_KEYS = {
    "crowdgpt_update",
    "version",
    "state",
    "text",
    "key",
    "reason",
    "reason_key",
    "file",
    "files",
    "attempt",
    "attempts",
    "wait",
}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get(port, path="/", host=None, method="GET"):
    """(status, headers, body) of one request to the loopback server, without following anything."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    if host:
        req.add_header("Host", host)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


class ScreenCase(unittest.TestCase):
    """A fake install folder, a fake release behind `requests.get`, and the hook's state put back after each test."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="crowdgpt-screen-"))
        self.addCleanup(shutil.rmtree, self.home, ignore_errors=True)
        self.names = list(release_files(client))
        self.served = {n: (REPO / n).read_bytes().replace(b"\r\n", b"\n") for n in self.names}
        self.pins = {n: hashlib.sha256(b).hexdigest() for n, b in self.served.items()}
        self.manifest_up = True
        self.broken = {}  # file name -> exceptions, one consumed per request
        self.on_get = None  # called with the file name before it is served
        self.sleeps = []
        self.events = []
        self.err = io.StringIO()
        for store in (client._REMOTE_EXTRA, client._UPDATE, client._UPDATE_SCREEN):
            self.addCleanup(lambda store=store, saved=dict(store): (store.clear(), store.update(saved)))
        self.addCleanup(
            lambda saved=list(client._REMOTE_MANIFEST): client._REMOTE_MANIFEST.__setitem__(slice(None), saved)
        )
        client._UPDATE_SCREEN.clear()

        def fetch():
            if not self.manifest_up:
                del client._REMOTE_MANIFEST[:]
                return None, None, None
            return signed_release(client, client.CLIENT_VERSION, dict(self.pins))

        def get(url, timeout=None):
            name = url[len(client.PACKAGE_URL) :]
            if self.on_get:
                self.on_get(name)
            if self.broken.get(name):
                raise self.broken[name].pop(0)
            return mock.Mock(content=self.served[name], raise_for_status=lambda: None)

        real_progress = client._package_progress

        def progress(event, **info):
            self.events.append((event, info))
            return real_progress(event, **info)

        for target, attr, new in (
            (client, "__file__", str(self.home / "client.py")),
            (client, "UPDATE_PUBKEYS", [PUBLIC_KEY]),
            (client, "_PACKAGE_RETRY_DELAYS", DELAYS),
            (client, "_fetch_remote_version", fetch),
            (client, "_package_progress", progress),
            (client.requests, "get", get),
            (client.time, "sleep", self.sleeps.append),
            (sys, "stderr", self.err),
        ):
            p = mock.patch.object(target, attr, new)
            p.start()
            self.addCleanup(p.stop)

    def kinds(self):
        return [e for e, _ in self.events]

    def lines(self):
        return self.err.getvalue().splitlines()


class FastPathTest(ScreenCase):
    def test_a_start_that_finds_its_package_reports_and_starts_nothing(self):
        client._ensure_package()
        del self.events[:]
        self.err.seek(0)
        self.err.truncate()
        client._UPDATE_SCREEN.clear()
        threads = threading.active_count()
        with mock.patch.object(client, "_update_screen_open", side_effect=AssertionError("screen on the fast path")):
            client._ensure_package()
        self.assertEqual(self.events, [])
        self.assertEqual(self.err.getvalue(), "")
        self.assertEqual(client._UPDATE_SCREEN, {})
        self.assertEqual(threading.active_count(), threads)

    def test_the_fast_path_of_a_real_start_imports_none_of_the_screen_modules(self):
        # Nothing the screen needs is imported at the top of client.py: it imports them when it opens.
        src = (REPO / "client.py").read_text(encoding="utf-8")
        top = "\n".join(l for l in src.split("\n") if l.startswith(("import ", "from ")))
        for module in ("http.server", "webview", "socket", "threading", "json"):
            self.assertNotRegex(top, rf"\b{re.escape(module)}\b", module)


class HookEventsTest(ScreenCase):
    def test_a_fetch_reports_each_step_once_in_order(self):
        client._ensure_package()
        n = len(self.names)
        self.assertEqual(self.kinds(), ["start", "checking"] + ["downloading", "verified"] * n + ["writing", "done"])
        self.assertEqual([i["name"] for e, i in self.events if e == "downloading"], self.names)
        self.assertEqual(self.events[-2], ("writing", {"count": n}))
        self.assertEqual(self.events[-1], ("done", {"count": n}))
        s = client._update_status()
        self.assertEqual((s["state"], s["file"], s["files"]), ("done", n, n))
        self.assertEqual(s["text"], "Update finished. CrowdGPT is starting.")

    def test_a_retry_reports_the_wait_with_its_seconds_and_reason_and_keeps_the_schedule(self):
        victim = self.names[9]
        self.broken[victim] = [OSError("connection reset by /home/someone/.cache/secret")]
        client._ensure_package()
        waits = [i for e, i in self.events if e == "waiting"]
        self.assertEqual(len(waits), 1)
        self.assertEqual(waits[0]["seconds"], DELAYS[0])
        self.assertIn(f"could not download {victim}", waits[0]["reason"])
        self.assertEqual(self.sleeps, [DELAYS[0]])  # the hook adds no pause of its own
        self.assertEqual(self.kinds().count("checking"), 2)
        self.assertEqual(self.kinds().count("downloading"), len(self.names) + 1)  # only the victim twice

    def test_the_status_during_a_wait_counts_down_and_says_why_in_plain_words(self):
        self.manifest_up = False
        seen = []

        def sleep(seconds):
            seen.append(client._update_status())
            self.manifest_up = True

        with mock.patch.object(client.time, "sleep", sleep):
            client._ensure_package()
        s = seen[0]
        self.assertEqual((s["state"], s["attempt"], s["attempts"]), ("waiting", 1, len(DELAYS)))
        self.assertIn(s["wait"], (DELAYS[0], DELAYS[0] - 1))
        self.assertEqual(s["reason"], "The download server did not answer, or the new version is not published yet.")
        self.assertEqual(s["text"], "The update is not finished yet. CrowdGPT will try again by itself.")
        self.assertEqual(client._update_status()["reason"], "")  # gone once the fetch went through

    def test_giving_up_reports_failed_once_and_still_raises_the_same_error(self):
        self.manifest_up = False
        with self.assertRaisesRegex(RuntimeError, "Nothing needs to be repaired: start the client again"):
            client._ensure_package()
        self.assertEqual(self.kinds(), ["start"] + ["checking", "waiting"] * len(DELAYS) + ["checking", "failed"])
        self.assertEqual(self.sleeps, list(DELAYS))
        s = client._update_status()
        self.assertEqual(s["state"], "failed")
        self.assertEqual(
            s["text"], "The update could not be finished. Start CrowdGPT again later; nothing needs to be repaired."
        )
        self.assertEqual(s["wait"], 0)

    def test_a_newer_release_reports_restarting_before_the_restart(self):
        order = []
        with (
            mock.patch.object(
                client,
                "_fetch_remote_version",
                lambda: client._Release(("99.0", "a" * 64, "b" * 64), (b"99.0\n", "sig")),
            ),
            mock.patch.object(client, "_download_new_client", lambda *a: ("code", "html")),
            mock.patch.object(client, "_apply_update", lambda files, manifest=None: True),
            mock.patch.object(
                client, "_restart_self", lambda resume=False: order.append(self.kinds()[-1]) or sys.exit(0)
            ),
            self.assertRaises(SystemExit),
        ):
            client._ensure_package()
        self.assertEqual(order, ["restarting"])
        self.assertEqual(self.events[-1], ("restarting", {"version": "99.0"}))
        self.assertEqual(client._update_status()["text"], "A newer version is available. CrowdGPT is restarting.")

    def test_a_hook_that_breaks_never_breaks_the_fetch(self):
        with mock.patch.object(client, "_update_say", side_effect=[OSError("stderr is gone")] + [None] * 999):
            client._ensure_package()
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        with mock.patch.object(client, "_update_status", side_effect=ValueError):
            client._package_progress("no such event", anything=1)  # unknown events are ignored
            client._package_progress("downloading", name="not a package file")


class TerminalTest(ScreenCase):
    def test_a_fetch_prints_plain_lines_before_logging_is_configured(self):
        client._ensure_package()
        n = len(self.names)
        self.assertEqual(
            self.lines(),
            [
                f"[update] CrowdGPT is getting the files of version {client.CLIENT_VERSION}.",
                "[update] Checking the new version.",
                f"[update] Downloading file 1 of {n}.",  # then at most one line every two seconds
                "[update] Saving the new files.",
                "[update] Update finished. CrowdGPT is starting.",
            ],
        )

    def test_a_wait_and_giving_up_say_what_happens_and_what_to_do(self):
        self.broken[self.names[0]] = [OSError("reset")] * (len(DELAYS) + 1)
        with self.assertRaises(RuntimeError):
            client._ensure_package()
        out = self.lines()
        self.assertIn(
            "[update] A file could not be downloaded. Please check the internet connection. "
            f"Trying again in {DELAYS[0]} seconds (try 1 of {len(DELAYS)}).",
            out,
        )
        self.assertIn(f"Trying again in {DELAYS[1]} seconds (try 2 of {len(DELAYS)}).", out[-3])
        self.assertEqual(
            out[-1],
            "[update] The update could not be finished. Start CrowdGPT again later; nothing needs "
            "to be repaired. A file could not be downloaded. Please check the internet connection.",
        )

    def test_a_terminal_that_cannot_be_written_to_is_survived(self):
        broken = mock.Mock(write=mock.Mock(side_effect=OSError("closed")))
        with mock.patch.object(sys, "stderr", broken):
            client._ensure_package()
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)


class PlainWordsTest(ScreenCase):
    MESSAGES = (
        "could not download crowdgpt/client/app/gui.py: HTTPSConnectionPool(host='raw.githubusercontent.com', port=443): "
        "Max retries exceeded (Caused by ProxyError('http://user:pw@proxy.corp:3128'))",
        "could not write crowdgpt/client/app/gui.py: [Errno 13] Permission denied: '/home/alice/CrowdGPT/crowdgpt/client/app/gui.py.new'",
        "crowdgpt/client/app/gui.py does not match the hash in the signed release",
        "crowdgpt/client/app/gui.py does not compile: invalid syntax (gui.py, line 3)",
        "the crowdgpt/client folder next to client.py is missing or is not version 4.23, and the signed release could not be read (no network, or not published yet)",
        "the signed release is now version 9.9 and its client.py could not be installed",
        "C:\\Users\\bob\\AppData\\Local\\CrowdGPT is odd",
    )

    def test_a_reason_never_carries_a_path_an_address_or_an_error_text(self):
        for message in self.MESSAGES:
            with self.subTest(message=message[:40]):
                reason = client._update_reason(message)
                self.assertNotRegex(reason, r"[/\\:\[\]'_]|crowdgpt|\.py|Errno|proxy|\d")
                self.assertTrue(reason.endswith("."))

    def test_the_status_of_every_step_holds_the_step_the_counts_and_the_version_only(self):
        seen = []
        real = client._package_progress

        def progress(event, **info):
            real(event, **info)
            seen.append(client._update_status())

        self.broken[self.names[3]] = [OSError("[Errno 13] Permission denied: '/home/alice/x'")]
        with mock.patch.object(client, "_package_progress", progress):
            client._ensure_package()
            for message in self.MESSAGES:
                progress("waiting", seconds=5, reason=message)
                progress("failed", reason=message)
        self.assertGreater(len(seen), 2 * len(self.names))
        home = str(self.home)
        for s in seen:
            self.assertEqual(set(s), STATUS_KEYS)
            text = json.dumps(s)
            self.assertNotIn(home, text)
            self.assertNotRegex(text, r"alice|bob|Errno|proxy|/home|\.py|crowdgpt/")
            self.assertEqual(s["version"], client.CLIENT_VERSION)


class PageTest(unittest.TestCase):
    def test_the_page_is_self_contained(self):
        page = client._UPDATE_HTML
        self.assertTrue(page.startswith("<!doctype html>"))
        for needle in (
            "http://",
            "https://",
            "//",
            "src=",
            "href=",
            "url(",
            "@import",
            "<link",
            "<img",
            "<iframe",
            "<form",
            "<button",
            "<input",
            "<a ",
        ):
            self.assertNotIn(needle, page, needle)
        self.assertEqual(page.count("<script>"), 1)
        self.assertEqual(re.findall(r"fetch\('([^']+)'", page), [client._UPDATE_STATUS_PATH])

    def test_the_page_uses_the_dashboard_colours_and_fonts(self):
        dashboard = (REPO / "client.html").read_text(encoding="utf-8")
        light, dark = (
            re.search(r":root\{([^}]*)\}", dashboard).group(1),
            re.search(r"body\.dark\{([^}]*)\}", dashboard).group(1),
        )
        page_light, page_dark = (
            re.search(r":root\{([^}]*)\}", client._UPDATE_HTML).group(1),
            re.search(r"\.dark\{([^}]*)\}", client._UPDATE_HTML).group(1),
        )
        for theirs, ours in ((light, page_light), (dark, page_dark)):
            colours = dict(re.findall(r"--([a-z-]+):(#[0-9a-f]{3,6})", theirs))
            for name, value in re.findall(r"--([a-z-]+):(#[0-9a-f]{3,6})", ours):
                name = {"card": "bg-soft", "soft": "bg-softer", "dim": "text-dim", "muted": "text-muted"}.get(
                    name, name
                )
                self.assertEqual(value, colours[name], name)
        self.assertIn('-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif', dashboard)
        self.assertIn('-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif', client._UPDATE_HTML)
        self.assertIn("'crowdgpt-theme'", dashboard)  # the saved light/dark choice is followed
        self.assertIn("'crowdgpt-theme'", client._UPDATE_HTML)


# The page's script, run in node against a stand-in for the few parts of the document it uses.
# Input (stdin): {"script": ..., "cases": [{"languages": [...], "language": "...", "status": {...}, "drop": bool}]}
# Output: for every case, what the page chose and what it shows.
PAGE_HARNESS = r"""
const vm = require('vm'), input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const settle = () => new Promise(r => setImmediate(r));
async function run(script, c) {
  const els = {}, make = () => ({textContent: '', className: '', style: {}});
  const doc = {documentElement: {className: '', lang: 'en'}, title: '', body: {className: ''},
               getElementById: id => els[id] || (els[id] = make())};
  let status = () => Promise.resolve(c.status), tick = null;
  const nav = {}; if (c.languages !== undefined) nav.languages = c.languages; if (c.language !== undefined) nav.language = c.language;
  const ctx = {document: doc, navigator: nav, pywebview: {api: {status: () => status()}}, localStorage: {getItem: () => null},
               setInterval: f => { tick = f; return 0; }, fetch: () => Promise.reject(new Error('no network in this test')), location: {reload() {}}};
  ctx.window = ctx; vm.createContext(ctx); vm.runInContext(script.replace('__DESKTOP__', '1'), ctx); await settle();
  if (c.drop) { status = () => Promise.reject(new Error('gone')); for (let i = 0; i < c.drop; i++) { tick(); await settle(); } }
  const t = id => els[id] ? els[id].textContent : null;
  return {picked: vm.runInContext('updPick()', ctx), html: doc.documentElement.lang, title: doc.title, h1: t('h1a') + 'CrowdGPT' + t('h1b'),
          ver: t('ver'), status: t('status'), count: t('count'), wait: t('wait'), reason: t('reason'), bar: els.bar && els.bar.className,
          width: els.fill && els.fill.style.width, body: doc.body.className};
}
(async () => {
  const ctx = vm.createContext({}); vm.runInContext(input.script.split('(function(){var L=')[0], ctx);
  const out = [];
  for (const c of input.cases) out.push(c.pick ? ctx.updLang(c.pick) : await run(input.script, c));
  console.log(JSON.stringify({out, langs: ctx.UPD_LANGS, dict: ctx.UPD_I18N}));
})().catch(e => { console.error(e); process.exit(1); });
"""


def page_script():
    page = client._UPDATE_HTML
    return page[page.index("<script>") + len("<script>") : page.index("</script>")]


def run_page(*cases):
    """(results, languages, dictionary) of the page's own script, run in node on each case."""
    done = subprocess.run(
        ["node", "-e", PAGE_HARNESS],
        input=json.dumps({"script": page_script(), "cases": list(cases)}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    return got["out"], got["langs"], got["dict"]


def placeholders(text):
    return sorted(re.findall(r"\{([a-z]+)\}", text))


@unittest.skipUnless(shutil.which("node"), "node not installed")
class LanguageTest(ScreenCase):
    """The page speaks the language of the browser (or of the system, in the window): the five of the dashboard."""

    def test_the_languages_are_those_of_the_dashboard_and_every_key_is_in_all_of_them(self):
        _, langs, words = run_page()
        dashboard = (REPO / "client.html").read_text(encoding="utf-8")
        select = re.search(r'<select[^>]*id="lang-select">(.*?)</select>', dashboard, re.DOTALL).group(1)
        self.assertEqual(langs, re.findall(r'<option value="([a-z]{2})"', select))
        self.assertEqual(langs, ["en", "fr", "es", "de", "tr"])
        same_everywhere = {"version", "clock_s", "clock_min"}  # "Version 4.26", "5 s": the same words in some languages
        for key, by_lang in words.items():
            with self.subTest(key=key):
                self.assertEqual(sorted(by_lang), sorted(langs))
                for lang, text in by_lang.items():
                    self.assertTrue(text.strip(), (key, lang))
                    self.assertEqual(placeholders(text), placeholders(by_lang["en"]), (key, lang))
                    self.assertNotRegex(text, r"[<>\\]", (key, lang))
                    if lang != "en" and key not in same_everywhere:
                        self.assertNotEqual(text, by_lang["en"], (key, lang))
        # The tone follows the dashboard: "vous" / "tú" / "du" / "siz", seen in the imperative of step_failed.
        for lang, verb in (("fr", "Relancez"), ("es", "Vuelve"), ("de", "Starte"), ("tr", "başlatın")):
            self.assertIn(verb, words["step_failed"][lang], lang)

    def test_the_language_is_picked_from_the_browser_languages_by_their_first_part(self):
        cases = [
            ({"languages": ["fr-CA"], "language": "fr-CA"}, "fr"),
            ({"languages": ["de"], "language": "de"}, "de"),
            ({"languages": ["tr-TR"], "language": "tr-TR"}, "tr"),
            ({"languages": ["es-419"], "language": "es-419"}, "es"),
            ({"languages": ["pt-BR"], "language": "pt-BR"}, "en"),
            ({"languages": [], "language": ""}, "en"),
            ({"languages": [""]}, "en"),
            ({"languages": ["en-GB"]}, "en"),
            ({"languages": ["EN_us"]}, "en"),
            ({"languages": ["FR_ca"]}, "fr"),
            ({"languages": ["zh-Hant-TW"]}, "en"),
            ({"languages": ["fra"]}, "en"),  # only the primary subtag counts
            ({"languages": ["pt-BR", "de-AT", "fr"]}, "de"),  # the first language of the list that the page has
            ({"languages": ["en-US", "fr"]}, "en"),  # a preferred English is not skipped
            ({"languages": ["ja", "ko"]}, "en"),
            ({"language": "tr"}, "tr"),  # no list: the single language
            ({"languages": [], "language": "es-ES"}, "es"),
            ({}, "en"),
        ]
        results, _, _ = run_page(
            *[c for c, _ in cases], *[{"pick": c["languages"]} for c, _ in cases if c.get("languages")]
        )
        for (case, expected), got in zip(cases, results):
            with self.subTest(case=case):
                self.assertEqual((got["picked"], got["html"]), (expected, expected))  # <html lang> follows
        self.assertEqual(results[len(cases) :], [e for c, e in cases if c.get("languages")])

    def statuses(self):
        """What the Python side puts in the status: every step, every plain reason, a long wait and the final failure."""
        seen = []
        real = client._package_progress

        def progress(event, **info):
            real(event, **info)
            seen.append(client._update_status())

        self.broken[self.names[3]] = [OSError("reset")]
        with mock.patch.object(client, "_package_progress", progress):
            client._ensure_package()
            progress("accelerators")
            progress("restarting", version="99.0")
            for message in PlainWordsTest.MESSAGES:
                progress("waiting", seconds=70, reason=message)
                progress("failed", reason=message)
        return json.loads(json.dumps(seen))

    def test_every_message_of_the_status_has_a_key_the_page_knows_and_is_shown_in_every_language(self):
        seen = self.statuses()
        self.assertEqual(
            {s["key"] for s in seen},
            {
                "step_start",
                "step_checking",
                "step_downloading",
                "step_writing",
                "step_accelerators",
                "step_waiting",
                "step_done",
                "step_restarting",
                "step_failed",
            },
        )
        self.assertEqual({s["reason_key"] for s in seen}, {"", *client._UPDATE_REASONS})
        source = __import__("inspect").getsource(client._package_progress)
        _, langs, words = run_page()
        for key in re.findall(r'key="([a-z_]+)"', source) + list(client._UPDATE_REASONS):
            self.assertIn(key, words, key)
        for key, english in client._UPDATE_REASONS.items():
            self.assertEqual(words[key]["en"], english, key)
        for lang in langs:
            results, _, _ = run_page(*[{"languages": [lang], "status": s} for s in seen])
            for s, got in zip(seen, results):
                with self.subTest(lang=lang, state=s["state"], key=s["key"], reason=s["reason_key"], file=s["file"]):
                    self.assertEqual(got["html"], lang)
                    self.assertEqual(got["body"], s["state"])
                    shown = [got[k] for k in ("title", "h1", "ver", "status", "count", "wait", "reason")]
                    self.assertFalse(
                        [t for t in shown if "{" in t or "}" in t or "undefined" in t or "null" in t], shown
                    )
                    self.assertEqual(got["ver"], words["version"][lang].replace("{v}", s["version"]))
                    self.assertEqual(got["status"], words[s["key"]][lang].replace("{v}", s["version"]))
                    self.assertEqual(got["reason"], words[s["reason_key"]][lang] if s["reason_key"] else "")
                    self.assertEqual(got["h1"], words["title"][lang].replace("{app}", "CrowdGPT"))
                    self.assertEqual(got["title"], got["h1"])
                    det = s["state"] == "downloading" and s["files"] > 0
                    self.assertEqual(
                        got["count"],
                        words["file_of"][lang].replace("{file}", str(s["file"])).replace("{files}", str(s["files"]))
                        if det
                        else "",
                    )
                    self.assertEqual(bool(got["wait"]), s["state"] == "waiting")
                    if lang == "en":  # English: exactly what Python says
                        self.assertEqual((got["status"], got["reason"]), (s["text"], s["reason"]))
                        self.assertEqual(got["ver"], f"Version {s['version']}")
                    if s["state"] == "waiting":  # the countdown runs on the clock: 70 s, then 69 s at most
                        self.assertRegex(
                            got["wait"],
                            "^"
                            + re.escape(words["next_try"][lang])
                            .replace(r"\{time\}", r"\d+ .+?")
                            .replace(r"\{attempt\}", str(s["attempt"]))
                            .replace(r"\{attempts\}", str(s["attempts"]))
                            + "$",
                        )
                    if lang != "en" and s["text"]:
                        self.assertNotEqual(got["status"], s["text"])

    def test_the_countdown_is_written_in_the_language_of_the_page(self):
        wait = {
            "crowdgpt_update": 1,
            "version": "4.26",
            "state": "waiting",
            "text": "x",
            "key": "step_waiting",
            "reason": "y",
            "reason_key": "reason_download",
            "file": 0,
            "files": 0,
            "attempt": 2,
            "attempts": 6,
            "wait": 5,
        }
        longer = dict(wait, wait=125)
        results, _, _ = run_page(
            *[{"languages": [l], "status": s} for l in ("en", "fr", "es", "de", "tr") for s in (wait, longer)]
        )
        self.assertEqual(
            [r["wait"] for r in results],
            [
                "Next try in 5 s (try 2 of 6)",
                "Next try in 2 min 05 s (try 2 of 6)",
                "Prochain essai dans 5 s (essai 2 sur 6)",
                "Prochain essai dans 2 min 05 s (essai 2 sur 6)",
                "Próximo intento en 5 s (intento 2 de 6)",
                "Próximo intento en 2 min 05 s (intento 2 de 6)",
                "Nächster Versuch in 5 s (Versuch 2 von 6)",
                "Nächster Versuch in 2 min 05 s (Versuch 2 von 6)",
                "Sonraki deneme 5 sn içinde (deneme 2/6)",
                "Sonraki deneme 2 dk 05 sn içinde (deneme 2/6)",
            ],
        )
        self.assertEqual(results[2]["bar"], "bar off")

    def test_a_key_the_page_does_not_know_is_shown_in_the_english_of_the_status(self):
        status = {
            "crowdgpt_update": 1,
            "version": "5.0",
            "state": "waiting",
            "text": "A step of a newer client.",
            "key": "step_from_the_future",
            "reason": "A new reason.",
            "reason_key": "reason_from_the_future",
            "file": 0,
            "files": 0,
            "attempt": 1,
            "attempts": 2,
            "wait": 3,
        }
        old = {k: v for k, v in status.items() if k not in ("key", "reason_key")}  # a status without keys at all
        results, _, _ = run_page({"languages": ["de"], "status": status}, {"languages": ["fr"], "status": old})
        for got in results:
            self.assertEqual((got["status"], got["reason"]), (status["text"], status["reason"]))

    def test_the_page_before_the_first_status_and_after_the_connection_is_lost_is_translated(self):
        status = {
            "crowdgpt_update": 1,
            "version": "4.26",
            "state": "downloading",
            "text": "Downloading the update.",
            "key": "step_downloading",
            "reason": "",
            "reason_key": "",
            "file": 3,
            "files": 9,
            "attempt": 0,
            "attempts": 0,
            "wait": 0,
        }
        done = dict(status, state="done", text="Update finished. CrowdGPT is starting.", key="step_done")
        results, _, words = run_page(
            *[{"languages": [l], "status": status, "drop": 5} for l in ("en", "fr", "tr")],
            *[{"languages": [l], "status": done, "drop": 1} for l in ("en", "de")],
            {"languages": ["fr"], "status": None},
        )
        for got, lang in zip(results[:3], ("en", "fr", "tr")):
            self.assertEqual((got["status"], got["bar"], got["count"]), (words["lost"][lang], "bar indet", ""))
        for got, lang in zip(results[3:5], ("en", "de")):
            self.assertEqual(got["status"], words["step_done"][lang])  # the last words stay once the program is over
        self.assertEqual(results[5]["status"], words["preparing"]["fr"])  # nothing came back yet
        self.assertEqual(results[5]["h1"], "Mise à jour de CrowdGPT")

    def test_the_page_stays_self_contained_and_keeps_its_english_without_a_script(self):
        page = client._UPDATE_HTML
        self.assertIn('<html lang="en">', page)
        self.assertIn('<span id="h1a">Updating </span><span class="app">CrowdGPT</span>', page)
        self.assertIn('<div id="status">Preparing the update.</div>', page)
        self.assertIn("<title>CrowdGPT</title>", page)
        self.assertNotRegex(
            page, r"Accept-Language|localStorage\.setItem|document\.cookie"
        )  # no saved setting, nothing sent about the machine


class StatusServerTest(ScreenCase):
    def serve(self, allowed=None, port=None):
        port = port or free_port()
        stop = client._update_screen_serve("127.0.0.1", port, allowed)
        self.addCleanup(stop)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                break
            except OSError:
                pause(0.02)
        return port, stop

    def test_it_serves_the_page_and_the_status_and_nothing_else(self):
        port, _ = self.serve()
        status, headers, body = http_get(port, "/?token=secret-web-token-0123456789")
        self.assertEqual(status, 200)
        self.assertEqual(body.decode(), client._UPDATE_HTML)
        self.assertEqual(headers["Content-Type"], "text/html; charset=utf-8")
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["X-Frame-Options"], "DENY")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertTrue(headers["Content-Security-Policy"].startswith("default-src 'none';"))
        self.assertIsNone(headers["Access-Control-Allow-Origin"])
        self.assertIsNone(headers["Set-Cookie"])
        self.assertEqual(headers["Server"].strip(), "CrowdGPT")  # no Python version

        status, headers, body = http_get(port, client._UPDATE_STATUS_PATH)
        self.assertEqual((status, headers["Content-Type"]), (200, "application/json"))
        self.assertEqual(json.loads(body), client._update_status())
        self.assertEqual(set(json.loads(body)), STATUS_KEYS)

        for path in ("/healthz", "/events", "/api/start", "/index.html", "/../client.py", "/checkpoints/web_token"):
            status, headers, body = http_get(port, path)
            self.assertEqual(
                (status, body.decode()), (503, client._UPDATE_HTML), path
            )  # "not ready", and the same page
        for method in ("POST", "PUT", "DELETE", "HEAD", "OPTIONS"):
            for path in ("/", client._UPDATE_STATUS_PATH, "/api/stop"):
                self.assertEqual(http_get(port, path, method=method)[0], 501, (method, path))
        self.assertNotIn("token", self.err.getvalue())  # requests are not logged
        self.assertNotIn("GET", self.err.getvalue())

    def test_it_answers_the_host_names_of_the_web_ui_only(self):
        port, _ = self.serve(allowed={"localhost", "127.0.0.1", "::1"})
        for host, expected in (
            (f"127.0.0.1:{port}", 200),
            (f"localhost:{port}", 200),
            ("LOCALHOST", 200),
            (f"[::1]:{port}", 200),
            (f"evil.example:{port}", 400),
            ("evil.example", 400),
            ("127.0.0.1.evil.example", 400),
            ("[bad", 400),
        ):
            for path in ("/", client._UPDATE_STATUS_PATH):
                status, _, body = http_get(port, path, host=host)
                self.assertEqual(status, expected, (host, path))
                if expected == 400:
                    self.assertEqual(body, b"")

    def test_it_follows_the_fetch_and_frees_the_port_when_the_fetch_ends(self):
        port = free_port()
        seen, pages = [], []

        def on_get(name):
            if self.names.index(name) % 20 == 0:
                seen.append(json.loads(http_get(port, client._UPDATE_STATUS_PATH)[2]))
                pages.append(http_get(port, "/")[0])

        self.on_get = on_get
        self.broken[self.names[40]] = [OSError("reset")]

        def sleep(seconds):
            self.sleeps.append(seconds)
            seen.append(json.loads(http_get(port, client._UPDATE_STATUS_PATH)[2]))

        with (
            mock.patch.object(client, "_update_screen_mode", lambda: "web"),
            mock.patch.object(client, "_update_screen_address", lambda: ("127.0.0.1", port, None)),
            mock.patch.object(client.time, "sleep", sleep),
        ):
            real_open = client._update_screen_open

            def open_and_wait():
                real_open()
                for _ in range(250):
                    try:
                        socket.create_connection(("127.0.0.1", port), 0.2).close()
                        return
                    except OSError:
                        pause(0.02)

            with mock.patch.object(client, "_update_screen_open", open_and_wait):
                started = time.monotonic()
                client._ensure_package()
                took = time.monotonic() - started
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertEqual(set(pages), {200})
        files = [s["file"] for s in seen if s["state"] == "downloading"]
        self.assertEqual(files, sorted(files))
        self.assertGreaterEqual(len(set(files)), 7)  # 1, 21, 41, ... of the package's files
        self.assertTrue(all(s["files"] == len(self.names) for s in seen if s["state"] == "downloading"))
        waiting = [s for s in seen if s["state"] == "waiting"]
        self.assertEqual(len(waiting), 1)
        self.assertEqual(waiting[0]["reason"], "A file could not be downloaded. Please check the internet connection.")
        self.assertEqual((waiting[0]["attempt"], waiting[0]["attempts"]), (1, len(DELAYS)))
        # The fetch is over: the port is free for the web UI at once, and nothing of the screen is left.
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds
            s.bind(("127.0.0.1", port))
        self.assertNotIn("stop", client._UPDATE_SCREEN)
        self.assertFalse([t for t in threading.enumerate() if t.name == "update-screen"])
        self.assertLess(took, 20)
        self.assertIn(f"[update] progress is also shown at http://127.0.0.1:{port}/", self.lines())

    def test_a_port_that_is_taken_never_stops_the_fetch(self):
        with socket.socket() as taken:
            taken.bind(("127.0.0.1", 0))
            taken.listen(1)
            port = taken.getsockname()[1]
            with (
                mock.patch.object(client, "_update_screen_mode", lambda: "web"),
                mock.patch.object(client, "_update_screen_address", lambda: ("127.0.0.1", port, None)),
            ):
                client._ensure_package()
            self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
            self.assertIn(
                f"[update] the update page cannot be shown: port {port} is in use. The update continues.", self.lines()
            )
            self.assertFalse([t for t in threading.enumerate() if t.name == "update-screen"])

    def test_an_address_that_cannot_be_read_never_stops_the_fetch(self):
        with (
            mock.patch.object(client, "_update_screen_mode", lambda: "web"),
            mock.patch.object(sys, "argv", ["client.py", "--web", "--web-port", "eighty"]),
        ):
            client._ensure_package()
        self.assertEqual(kept_version(client, self.home), client.CLIENT_VERSION)
        self.assertTrue(any("the update page cannot be shown (ValueError" in l for l in self.lines()), self.lines())

    def test_giving_up_keeps_the_last_message_for_an_open_page_then_frees_the_port(self):
        port, stop = self.serve()
        client._UPDATE_SCREEN.update(mode="web", stop=stop)
        http_get(port, client._UPDATE_STATUS_PATH)  # a page is open
        self.manifest_up = False
        waited = []
        real_wait = threading.Event.wait

        def wait(event, timeout=None):
            if timeout == 4.0:
                waited.append(json.loads(http_get(port, client._UPDATE_STATUS_PATH)[2]))
                return False
            return real_wait(event, timeout)

        with mock.patch.object(threading.Event, "wait", wait), self.assertRaises(RuntimeError):
            client._ensure_package()
        self.assertEqual([s["state"] for s in waited], ["failed"])
        self.assertIn("nothing needs to be repaired", waited[0]["text"])
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds
            s.bind(("127.0.0.1", port))


class CommandLineTest(unittest.TestCase):
    """The run mode and the web address, read as argparse and web_config.py will read them."""

    def mode(self, *argv, name="__main__", env=None, platform="linux"):
        env = {"DISPLAY": ":0"} if env is None else env
        with (
            mock.patch.object(sys, "argv", ["client.py", *argv]),
            mock.patch.object(client, "__name__", name),
            mock.patch.dict(client.os.environ, env, clear=True),
            mock.patch.object(sys, "platform", platform),
        ):
            return client._update_screen_mode()

    def address(self, *argv, env=None):
        with (
            mock.patch.object(sys, "argv", ["client.py", *argv]),
            mock.patch.dict(client.os.environ, env or {}, clear=True),
        ):
            return client._update_screen_address()

    def test_the_mode_follows_the_command_line(self):
        for argv, expected in (
            ((), "desktop"),
            (("--server", "http://x"), "desktop"),
            (("--no-update", "--debug"), "desktop"),
            (("--web",), "web"),
            (("--headless", "--web"), "web"),
            (("--web", "--web-port=9000"), "web"),
            (("--headless",), None),
            (("--hea",), None),
            (("--headless", "--tui"), None),
            (("--doctor",), None),
            (("--doctor", "--json"), None),
            (("--do",), None),
            (("--version",), None),
            (("--repair",), None),
            (("--rep",), None),
            (("--web", "--repair"), None),
            (("--headless", "--repair"), None),
            (("--register", "--user", "a"), None),
            (("--reg",), None),
            (("--login",), None),
            (("--l",), None),
            (("-h",), None),
            (("--help",), None),
            (("--web", "--doctor"), None),
            (("--web", "--version"), None),
            (("--web-port", "9000"), "desktop"),
            (("--web-host=0.0.0.0",), "desktop"),
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.mode(*argv), expected)

    def test_no_screen_when_loaded_as_a_module_or_switched_off_or_without_a_display(self):
        self.assertIsNone(self.mode(name="client"))
        self.assertIsNone(self.mode("--web", name="crowdgpt_client_under_test"))
        self.assertIsNone(self.mode(env={"DISPLAY": ":0", "CROWDGPT_UPDATE_SCREEN": "0"}))
        self.assertIsNone(self.mode("--web", env={"CROWDGPT_UPDATE_SCREEN": "0"}))
        self.assertIsNone(self.mode(env={}))  # Linux, no display: terminal lines
        self.assertEqual(self.mode(env={"WAYLAND_DISPLAY": "wayland-0"}), "desktop")
        self.assertEqual(self.mode(env={"QT_QPA_PLATFORM": "offscreen"}), "desktop")
        self.assertEqual(self.mode("--web", env={}), "web")  # a browser elsewhere shows it
        self.assertEqual(self.mode(env={}, platform="win32"), "desktop")
        self.assertEqual(self.mode(env={}, platform="darwin"), "desktop")

    def test_the_address_is_the_one_the_web_ui_will_use(self):
        loop = {"localhost", "127.0.0.1", "::1"}
        for argv, env, expected in (
            ((), {}, ("127.0.0.1", 8765, loop)),
            (
                ("--web-port", "9001"),
                {"CROWDGPT_WEB_PORT": "9002"},
                ("127.0.0.1", 9001, loop),
            ),  # a flag beats its variable
            (("--web-port=9001",), {}, ("127.0.0.1", 9001, loop)),
            (("--web-p", "9001", "--web-h", "127.0.0.2"), {}, ("127.0.0.2", 9001, loop | {"127.0.0.2"})),
            ((), {"CROWDGPT_WEB_PORT": " 9002 ", "CROWDGPT_WEB_HOST": " 0.0.0.0 "}, ("0.0.0.0", 9002, None)),
            (
                (),
                {"CROWDGPT_WEB_PORT": "", "CROWDGPT_WEB_HOST": ""},
                ("127.0.0.1", 8765, loop),
            ),  # empty counts as unset
            (("--web-host", "127.0.0.1"), {"CROWDGPT_WEB_HOST": "0.0.0.0"}, ("127.0.0.1", 8765, loop)),
            (
                ("--web-ho", "127.0.0.1"),
                {"CROWDGPT_WEB_HOST": "0.0.0.0"},
                ("127.0.0.1", 8765, loop),
            ),  # never wider than asked
            (("--web-host", "::"), {}, ("::", 8765, None)),
            (("--gpu", "2"), {}, ("127.0.0.1", 8767, loop)),  # GPU N listens on 8765 + N
            ((), {"CROWDGPT_GPU": "1"}, ("127.0.0.1", 8766, loop)),
            (("--gpu", "2", "--web-port", "9001"), {}, ("127.0.0.1", 9001, loop)),
            (("--gpu", "2"), {"CROWDGPT_WEB_PORT": "9002"}, ("127.0.0.1", 9002, loop)),
            (("--gpus", "0,1"), {}, ("127.0.0.1", 8765, loop)),
            (
                (),
                {"CROWDGPT_WEB_ALLOWED_HOSTS": "Box.lan, 10.0.0.5"},
                ("127.0.0.1", 8765, loop | {"box.lan", "10.0.0.5"}),
            ),
            ((), {"CROWDGPT_WEB_ALLOWED_HOSTS": "*"}, ("127.0.0.1", 8765, None)),
        ):
            with self.subTest(argv=argv, env=env):
                self.assertEqual(self.address(*argv, env=env), expected)

    def test_a_port_the_web_ui_would_refuse_is_refused(self):
        for argv, env in (
            (("--web-port", "0"), {}),
            (("--web-port", "70000"), {}),
            ((), {"CROWDGPT_WEB_PORT": "http"}),
        ):
            with self.subTest(argv=argv, env=env), self.assertRaises(ValueError):
                self.address(*argv, env=env)

    def test_the_defaults_repeated_here_are_those_of_the_package(self):
        # client.py cannot import these before the package is fetched, so it repeats them.
        config = (REPO / "crowdgpt/client/app/web_config.py").read_text(encoding="utf-8")
        arguments = (REPO / "crowdgpt/client/app/arguments.py").read_text(encoding="utf-8")
        hosts = (REPO / "crowdgpt/client/app/web_hosts.py").read_text(encoding="utf-8")
        self.assertIn('pick("web_host", "CROWDGPT_WEB_HOST") or "127.0.0.1"', config)
        self.assertIn('pick("web_port", "CROWDGPT_WEB_PORT")', config)
        self.assertIn("port = 8765 if raw is None else int(raw)", config)
        self.assertIn("args.web_port = 8765 + args.gpu", arguments)
        self.assertIn('env.get("CROWDGPT_WEB_ALLOWED_HOSTS")', config)
        self.assertIn('_LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")', hosts)
        for flag in (
            "--headless",
            "--web",
            "--web-host",
            "--web-port",
            "--gpu",
            "--doctor",
            "--version",
            "--register",
            "--login",
        ):
            self.assertIn(f'"{flag}"', arguments)


if __name__ == "__main__":
    unittest.main()
