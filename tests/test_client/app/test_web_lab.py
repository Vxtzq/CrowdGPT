"""Exercise Lab through the web bridge without installing packages or sending updates."""
import importlib.util
import threading
import unittest
from unittest import mock

from crowdgpt.client.app import web_app, web_sink
from support.stub_client import client


_HAVE_WEB = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "uvicorn"))


@unittest.skipUnless(_HAVE_WEB, "needs fastapi, uvicorn and httpx")
class WebLab(unittest.TestCase):
    token = "test-web-session-token"

    def setUp(self):
        api = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        api.thread = None
        api.username = None
        api.auth_token = "test-cli-login"
        api.stop_event = threading.Event()
        api.stop_after_current_event = threading.Event()
        api.emit = mock.Mock()
        api._lab = self.job = client.jsapi.lab.Lab(api)
        self.addCleanup(self.job.abort)
        patch = mock.patch.object(client.jsapi.lab.lab_runner, "run", return_value="done")
        self.run_lab = patch.start()
        self.addCleanup(patch.stop)

    def browser(self, token=None):
        from fastapi.testclient import TestClient
        app = web_app.create_web_app(self.api, {"html": "page", "token": token, "allowed_hosts": {"testserver"}})
        return TestClient(app)

    def test_requires_both_web_auth_and_runner(self):
        public = self.browser()
        guarded = self.browser(self.token)
        self.api._lab = None
        no_runner = self.browser(self.token)
        for action in ("lab_queue", "lab_setup_answer", "lab_cancel", "lab_finish_block"):
            path = "/api/" + action
            self.assertEqual(public.post(path, json=[]).status_code, 404)
            self.assertEqual(guarded.post(path, json=[]).status_code, 401)
            self.assertEqual(no_runner.post(path, json=[], headers={"Authorization": "Bearer " + self.token}).status_code, 404)
        self.assertEqual(guarded.get("/events").status_code, 401)
        self.run_lab.assert_not_called()

    def test_no_host_browser_or_cross_site_requests(self):
        c = self.browser(self.token)
        c.get("/", params={"token": self.token})
        for action in ("lab_results", "lab_status"):
            self.assertEqual(c.post("/api/" + action, json=[]).status_code, 404)
        path = "/api/lab_queue"
        self.assertEqual(c.post(path, content="[]", headers={"Content-Type": "text/plain"}).status_code, 415)
        self.assertEqual(c.post(path, json=[], headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.assertEqual(c.post(path, json=[], headers={"Origin": "https://example.org"}).status_code, 403)
        self.assertEqual(c.post(path, json=["pilot"]).status_code, 400)
        self.run_lab.assert_not_called()

    def test_async_startup_choice_requires_consent_and_reaches_host(self):
        c = self.browser(self.token)
        c.headers["Authorization"] = "Bearer " + self.token
        for mode in ("pilot_direct", "pilot_optimize", "pilot_peer",
                     "pilot_direct_fp32", "pilot_direct_cpu", "pilot_direct_mps",
                     "pilot_peer_fp32", "pilot_peer_cpu", "pilot_peer_mps"):
            self.run_lab.reset_mock()
            args = [mode, "now", 30, False]
            c.post("/api/lab_queue", json=args+[False])
            self.run_lab.assert_not_called()
            self.assertEqual(c.post("/api/lab_queue", json=args+[True]).status_code, 204)
            worker = self.job.worker
            if worker:
                worker.join(3)
            self.run_lab.assert_called_once()
            self.assertEqual(self.run_lab.call_args.args[:2], (mode, 30))

    def test_consent_and_one_setup_answer_across_tabs(self):
        c = self.browser(self.token)
        c.headers["Authorization"] = "Bearer " + self.token
        offered = threading.Event()
        answers = []

        def pilot(mode, minutes, cancel, notify, *, replies, **kwargs):
            notify({"event": "offer", "phase": "torch"})
            offered.set()
            answers.append(replies.get(timeout=5))
            notify({"event": "submitted", "steps": 3, "total": 3})
            return "done"

        self.run_lab.side_effect = pilot
        for consent in (False, 1, "true", None):
            c.post("/api/lab_queue", json=["pilot", "now", 30, False, consent])
            self.assertEqual(self.job.state["event"], "refused")
        self.run_lab.assert_not_called()
        args = ["pilot", "now", 30, False, True]
        self.assertEqual(c.post("/api/lab_queue", json=args).status_code, 204)
        self.assertTrue(offered.wait(3))
        worker = self.job.worker
        choice = self.job.state["choice"]
        c.post("/api/lab_queue", json=args)
        for reply in (["expired", True], [choice, 1], [choice, False], [choice, True]):
            self.assertEqual(c.post("/api/lab_setup_answer", json=reply).status_code, 204)
        worker.join(3)
        self.run_lab.assert_called_once()
        self.assertEqual(answers, [False])
        self.assertTrue(self.job.replies.empty())
        self.assertEqual(self.job.state, {"event": "done", "busy": False})


class LabReplay(unittest.TestCase):
    def test_reconnect_keeps_results_and_only_the_current_prompt(self):
        sink = web_sink.WebSink()

        def emit(event, **data):
            sink._publish("lab", event, dict(data, event=event))

        def events(last=None):
            return [frame.split("data: ")[1].strip() for frame in sink.backlog(last)]

        emit("starting", mode="speed")
        emit("offer")
        self.assertEqual(events(), ["starting", "offer"])
        emit("setup")
        emit("stage")
        emit("progress")
        emit("result")
        emit("stage")
        emit("skipped")
        emit("recommended")
        emit("done")
        self.assertEqual(events(), ["starting", "result", "stage", "skipped", "recommended", "done"])
        self.assertEqual(events(8), ["recommended", "done"])
        emit("starting", mode="pilot", repeat=True)
        emit("session")
        emit("stage")
        emit("progress")
        emit("verification")
        self.assertEqual(events(), ["starting", "session", "stage", "progress", "verification"])
        emit("finishing")
        emit("verification")
        self.assertEqual(events(), ["starting", "session", "stage", "finishing", "verification"])
        emit("download")
        emit("transfer")
        emit("transfer")
        emit("verification")
        self.assertEqual(events(), ["starting", "session", "stage", "transfer", "verification"])
        emit("stage")
        self.assertNotIn("transfer", events())
        emit("starting", mode="receipt")
        emit("lab_version", version="4.12", fallback=True)
        emit("full_checks")
        emit("done")
        self.assertEqual(events(), ["starting", "lab_version", "full_checks", "done"])
        emit("starting", mode="speed")
        self.assertEqual(events(), ["starting"])
        sink._publish("logged_out", "logout", {})
        self.assertEqual(events(), ["logout"])
