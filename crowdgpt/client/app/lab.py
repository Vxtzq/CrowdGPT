"""One explicit, non-persistent SENECA job per client process."""
import threading
import time
import queue
import secrets

from crowdgpt.client.app import lab_runner, update_policy
from crowdgpt.client.transfer import upload
from crowdgpt.client.device import burn_backend
from crowdgpt.client.core import training_opts


class Lab:
    RESULTS_URL = "https://seneca-lm.net/?study=community#results"

    def __init__(self, api):
        self.api = api
        self.lock = threading.RLock()
        self.pending = None
        self.cancel = threading.Event()
        self.worker = None
        self.state = {"event":"idle", "busy":False}
        self.closing = False
        self.owns_stop = False
        self.boundary = False
        self.choice = None
        self.replies = queue.Queue()
        self.finish_requested = False
        self.repeat = False

    def busy(self):
        return self.pending is not None

    def _signed_in(self):
        # A session restored by --token need not include a username.
        return bool(self.api.username or getattr(self.api, "auth_token", None))

    def publish(self, event):
        with self.lock:
            if event["event"] == self.state["event"] == "block_failed" and not self.busy():
                # Preserve the last block's failure category on worker exit.
                event = self.state.copy()
            if event["event"]=="enrollment_limit":
                # The worker emits a final, non-busy event. Preserve the same
                # deadline through that transition and Web UI replays.
                if self.state["event"]=="enrollment_limit" and not self.busy():
                    event = self.state.copy()
                else:
                    seconds = event.get("eta")
                    if type(seconds) is int and 0 < seconds <= 7*86400:
                        event = dict(event,retryAt=int(time.time())+seconds)
            if event["event"]=="offer":
                self.choice = secrets.token_hex(12)
                event = dict(event,choice=self.choice)
            self.state = dict(event,busy=self.busy())
            if self.busy() and self.finish_requested:
                self.state["finishing"] = True
            self.api.emit("lab", self.state)

    def answer(self, choice, install):
        with self.lock:
            if (self.busy() and not self.cancel.is_set() and self.choice and
                    choice==self.choice and type(install) is bool):
                self.choice = None
                self.publish({"event":"setup"})  # dismiss the prompt in every connected browser
                self.replies.put(install)

    def finish_block(self):
        with self.lock:
            if (self.pending and self.pending[0] in lab_runner.ASYNC and self.worker
                    and not self.finish_requested and not self.cancel.is_set() and not self.choice):
                self.finish_requested = True
                self.replies.put(b's')
                self.publish({"event":"finishing"})

    def queue(self, mode, when, minutes, resume, consent, repeat=False):
        with self.lock:
            api = self.api
            running = api.thread is not None and api.thread.is_alive()
            if (self.closing or self.busy() or not self._signed_in() or
                    mode not in lab_runner.MODES or when not in ("now","after","idle") or
                    type(minutes) is not int or not 1<=minutes<=1440 or
                    type(resume) is not bool or consent is not True or
                    type(repeat) is not bool or (repeat and mode not in lab_runner.ASYNC) or
                    (mode=="receipt" and (when!="now" or running or resume)) or
                    update_policy._REPAIR_RUNNING.locked() or getattr(api,"_restart_pending",False) or
                    (running and (api.stop_event.is_set() or api.stop_after_current_event.is_set())) or
                    (running and burn_backend.is_burn_backend(getattr(api, "selected_backend", "auto"))) or
                    (running and when=="now") or (not running and when=="after") or
                    (not running and resume)):
                if not self.busy():
                    self.publish({"event":"refused"})
                return
            self.cancel.clear()
            self.choice = None
            self.replies = queue.Queue()
            self.finish_requested = False
            self.repeat = repeat
            self.boundary = False
            self.pending = (mode,when,minutes,resume)
            self.publish({"event":"queued" if when=="after" else "idle_wait" if when=="idle" else "starting",
                          "mode":mode, "when":when, "minutes":minutes, "resume":resume, "repeat":repeat})
            if running:
                if when=="after":
                    self.arm()
                # Idle is signalled only by round_wait before a task or pool exists.
                return
            self.launch(None, delay=60 if when=="idle" else 0)

    def arm(self):
        self.owns_stop = True
        self.api.stop_after_current_event.set()
        self.api.emit("stop_after_current",{"pending":True})

    def cooldown(self):
        with self.lock:
            if (self.pending and self.pending[1]=="idle" and not self.owns_stop
                    and not self.api.stop_event.is_set() and not self.api.stop_after_current_event.is_set()):
                self.arm()

    def training_ended(self):
        with self.lock:
            if self.pending and not self.worker:
                if self.owns_stop and self.boundary and not self.api.stop_event.is_set():
                    self.launch(self.api.thread)
                else:
                    self.abort()

    def abort(self, closing=False):
        with self.lock:
            self.closing |= closing
            if not self.pending:
                return
            self.cancel.set()
            if self.owns_stop:
                self.api.stop_after_current_event.clear()
                self.api.emit("stop_after_current",{"pending":False})
                self.owns_stop = False
            if not self.worker:
                self.pending = None
                self.publish({"event":"cancelled"})
            else:
                self.publish({"event":"stopping"})

    def launch(self, previous, delay=0):
        self.worker = threading.Thread(target=self.execute,args=(previous,delay),
                                       name="seneca-lab",daemon=False)
        self.worker.start()

    def execute(self, previous, delay):
        mode, _, minutes, resume = self.pending
        result = "cancelled"
        try:
            if previous:
                previous.join()
                self.api._stop_activity_monitor()
            if delay and self.cancel.wait(delay):
                return
            if upload._upload_active():
                self.publish({"event":"draining"})
            while upload._upload_active():
                if self.cancel.wait(.25):
                    return
            if self.cancel.is_set() or update_policy._REPAIR_RUNNING.locked():
                return
            self.publish({"event":"starting"})
            # A stopped PyTorch client can retain a large allocator cache.
            import gc
            import sys
            torch = sys.modules.get("torch")
            if mode!="receipt" and torch is not None and getattr(getattr(torch, "cuda", None), "is_initialized", lambda: False)():
                gc.collect()
                torch.cuda.empty_cache()
            result = lab_runner.run(mode,minutes,self.cancel,self.publish,
                                    vram_gb=getattr(self.api, "vram_gb", 0),replies=self.replies,
                                    repeat=self.repeat,attention=training_opts.effective_attn())
        except Exception:
            result = "failed"
        finally:
            with self.lock:
                if self.cancel.is_set():
                    result = "cancelled"
                elif self.finish_requested and result=="done":
                    result = "paused"
                self.worker = None
                self.choice = None
                self.pending = None
                if self.owns_stop:
                    self.api.stop_after_current_event.clear()
                    self.owns_stop = False
                self.publish({"event":result})
                if (resume and previous and result=="done" and not self.closing
                        and not self.api.stop_event.is_set() and self._signed_in()):
                    self.api.start()


class DesktopLab:
    """The desktop bridge. Token-protected web sessions share a subset of its actions."""
    _lab = None

    def lab_queue(self, mode, when, minutes, resume, consent, repeat=False):
        if self._lab:
            self._lab.queue(mode,when,minutes,resume,consent,repeat)

    def lab_finish_block(self):
        if self._lab:
            self._lab.finish_block()

    def lab_cancel(self):
        if self._lab:
            self._lab.abort()

    def lab_setup_answer(self, choice, install):
        if self._lab:
            self._lab.answer(choice,install)

    def lab_status(self):
        if self._lab:
            self.emit("lab", dict(self._lab.state, preferred=lab_runner.preferred_startup()))

    def lab_results(self):
        if self._lab:
            import webbrowser
            webbrowser.open(self._lab.RESULTS_URL)
