"""The terminal dashboard's event handling: client events become dashboard state."""

import time

from crowdgpt.client.app import tui_text, update_policy


class DashboardEvents:
    """Turns client events into the dashboard's state."""

    def handle_event(self, event, data):
        payload = data if isinstance(data, dict) else {}
        with self._lock:
            if event == "log":
                self._logs.append((time.time(), "INFO", str(data)))
            elif event == "status":
                self.status = str(data).lower()
            elif event in ("stats", "cal_stats"):
                step = tui_text._num_or_none(payload.get("step"))
                target = tui_text._num_or_none(payload.get("target", payload.get("total")))
                loss = tui_text._num_or_none(payload.get("loss"))
                self.next_token_ce = tui_text._num_or_none(payload.get("next_token_ce"))
                tps = tui_text._num_or_none(payload.get("tps"))
                time_left = tui_text._num_or_none(payload.get("time_left"))
                round_no = tui_text._num_or_none(payload.get("round"))
                if step is not None:
                    self.step = int(step)
                if target is not None:
                    self.target = int(target)
                if loss is not None and loss > 0:
                    self.loss = loss
                    self._losses.append(loss)
                    if self.best_loss is None or loss < self.best_loss:
                        self.best_loss = loss
                if tps is not None:
                    self.tps = tps
                if time_left is not None:
                    self.time_left = time_left
                if round_no is not None:
                    self.round = int(round_no)
            elif event == "model_preview":
                cards = payload.get("cards") or []
                self._previews = [dict(card) for card in cards if isinstance(card, dict)][:8]
                step = tui_text._num_or_none(payload.get("step"))
                if step is not None:
                    self._preview_step = int(step)
            elif event == "overlay_show":
                self.overlay_title = str(payload.get("title_key") or "")
                self.overlay_indeterminate = bool(payload.get("indeterminate"))
                self.overlay_done = 0
                self.overlay_total = 0
            elif event == "overlay_progress":
                self.overlay_done = tui_text._num_or_none(payload.get("done")) or 0
                self.overlay_total = tui_text._num_or_none(payload.get("total")) or 0
            elif event == "overlay_hide":
                self.overlay_title = ""
                self.overlay_done = 0
                self.overlay_total = 0
            elif event == "meta":
                self.backend = str(payload.get("backend") or self.backend)
            elif event == "login_success":
                self.username = str(payload.get("username") or self.username)
            elif event == "login_error":
                self.status = "error"
                self._logs.append((time.time(), "ERROR", f"Authentication failed: {payload.get('code', 'unknown')}"))
            elif event == "started":
                self.started_at = time.time()
            elif event == "update_available":
                self._logs.append((time.time(), "WARNING", update_policy._available_text(payload.get("version"))))
            elif event == "stopped":
                self.status = "stopped"
            elif event == "backends":
                self.backend = str(payload.get("current") or self.backend)
