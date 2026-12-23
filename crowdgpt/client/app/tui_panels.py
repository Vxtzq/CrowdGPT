"""The terminal dashboard's rendering: its panels and layout."""

import datetime

from crowdgpt.client.app import richlib, tui_labels, tui_text


class DashboardPanels:
    """Draws the dashboard: header, training, loss graph, predictions, activity."""

    def _header_panel(self, snap, width):
        status_key = "paused" if snap["paused"] else snap["status"]
        status_text, status_style = tui_labels._TUI_STATUS.get(status_key, (status_key.title(), "white"))
        if snap["overlay_title"] and not snap["paused"]:
            overlay = tui_labels._TUI_OVERLAY.get(snap["overlay_title"], snap["overlay_title"])
            if snap["overlay_total"] > 0:
                overlay += f" {100.0 * snap['overlay_done'] / snap['overlay_total']:.0f}%"
            status_text = overlay
        title = richlib.Text()
        title.append("CrowdGPT", style="bold cyan")
        title.append("  terminal trainer", style="dim")
        title.append(f"   {snap['username']}", style="bold")
        if width >= 100:
            title.append(f" · {snap['server']}", style="dim")
        if snap["backend"]:
            title.append(f" · {snap['backend']}", style="dim")
        row = richlib.Table.grid(expand=True)
        row.add_column(ratio=1)
        row.add_column(justify="right")
        row.add_row(title, richlib.Text(f"● {status_text}", style=status_style))
        return richlib.Panel(row, box=richlib.rich_box.ROUNDED, border_style="cyan", padding=(0, 1))

    def _training_panel(self, snap, width):
        target = snap["target"]
        step = snap["step"]
        pct = (100.0 * step / target) if target > 0 else 0.0
        step_line = richlib.Text()
        step_line.append("Step ", style="dim")
        step_line.append(tui_text._fmt_int(step), style="bold")
        step_line.append(f" / {tui_text._fmt_int(target)}", style="dim")
        step_line.append(f"   {pct:5.1f}%", style="bold green")
        if snap["round"]:
            step_line.append(f"   round {snap['round']}", style="dim")
        bar = tui_text._bar_text(pct, max(12, width - 8))
        metrics = richlib.Text()
        metrics.append("loss ", style="dim")
        metrics.append(f"{snap['loss']:.4f}" if snap["loss"] is not None else "—", style="bold yellow")
        if snap.get("next_token_ce") is not None:
            metrics.append(f"   next-token CE {snap['next_token_ce']:.4f}", style="cyan")
        if snap["best_loss"] is not None:
            metrics.append("   best ", style="dim")
            metrics.append(f"{snap['best_loss']:.4f}", style="yellow")
        metrics.append("   tps ", style="dim")
        metrics.append(f"{snap['tps']:.0f}" if snap["tps"] is not None else "—", style="cyan")
        metrics.append("   eta ", style="dim")
        metrics.append(tui_text._fmt_eta(snap["time_left"]), style="cyan")
        if target <= 0 and not snap["losses"]:
            body = richlib.Group(richlib.Text("Waiting for a training assignment…", style="dim italic"), bar)
        else:
            body = richlib.Group(step_line, bar, metrics)
        return richlib.Panel(body, title="Training", box=richlib.rich_box.ROUNDED, border_style="green", padding=(0, 1))

    def _graph_panel(self, snap, width, rows=6):
        losses = snap["losses"]
        if losses:
            chart = tui_text._area_chart(losses, max(16, width - 4), rows=rows)
            axis = richlib.Text()
            axis.append(f"min {min(losses):.4f}", style="dim")
            axis.append(f"   max {max(losses):.4f}", style="dim")
            axis.append(f"   latest {losses[-1]:.4f}", style="bold yellow")
            body = richlib.Group(*chart, axis)
        else:
            body = richlib.Text("Waiting for the first loss value…", style="dim italic")
        point_label = "point" if len(losses) == 1 else "points"
        return richlib.Panel(
            body,
            title=f"Loss history · {len(losses)} {point_label}",
            box=richlib.rich_box.ROUNDED,
            border_style="yellow",
            padding=(0, 1),
        )

    @staticmethod
    def _clip(text, limit, *, tail=False):
        text = " ".join(str(text).split())
        if limit <= 0:
            return ""
        if len(text) <= limit:
            return text
        if tail and limit > 1:
            return "…" + text[-(limit - 1) :]
        return text[: max(0, limit - 1)] + "…"

    def _predictions_panel(self, snap, wide, width):
        content_width = max(20, width - 4)
        context_limit = max(10, content_width - 31)
        lines = []
        limit = 8 if wide else 2
        for card in snap["previews"][:limit]:
            context = self._clip(card.get("context", ""), context_limit, tail=True)
            prediction = self._clip(card.get("pred", ""), 10)
            target = self._clip(card.get("target", ""), 10)
            match = bool(card.get("match"))
            prob = tui_text._num_or_none(card.get("prob"))
            line = richlib.Text(no_wrap=True, overflow="ellipsis")
            line.append("✓ " if match else "✗ ", style="bold green" if match else "bold red")
            line.append(context, style="white")
            line.append(" → ", style="dim")
            line.append(prediction, style="bold cyan" if match else "bold red")
            if not match:
                line.append(" ≠ ", style="dim")
                line.append(target, style="yellow")
            if prob is not None:
                line.append(f" {prob * 100:.1f}%", style="cyan")
            lines.append(line)
        if not lines:
            lines = [richlib.Text("Waiting for the first model prediction…", style="dim italic")]
        title = "Model predictions"
        if snap["previews"]:
            title += f" · step {tui_text._fmt_int(self._preview_step)}"
        return richlib.Panel(
            richlib.Group(*lines), title=title, box=richlib.rich_box.ROUNDED, border_style="magenta", padding=(0, 1)
        )

    def _activity_panel(self, snap, wide, width):
        logs = snap["logs"]
        limit = 10 if wide else 2
        message_limit = max(12, width - 12)
        lines = []
        for timestamp, level, message in logs[-limit:]:
            line = richlib.Text(no_wrap=True, overflow="ellipsis")
            line.append(datetime.datetime.fromtimestamp(timestamp).strftime("%H:%M:%S "), style="dim")
            style = "red" if level in ("ERROR", "CRITICAL") else "yellow" if level == "WARNING" else "white"
            line.append(self._clip(message, message_limit, tail=True), style=style)
            lines.append(line)
        if not lines:
            lines = [richlib.Text("No activity yet.", style="dim italic")]
        return richlib.Panel(
            richlib.Group(*lines), title="Activity", box=richlib.rich_box.ROUNDED, border_style="blue", padding=(0, 1)
        )

    def render(self):
        if not richlib._RICH_OK:
            return richlib.Text("rich is not installed", style="red")
        try:
            snap = self.snapshot()
            width = self.console.width or 100
            height = self.console.height or 24
            wide = width >= 100 and height >= 28
            column_width = max(20, int(width * 0.5)) if wide else width
            panel_width = column_width - 4
            header = self._header_panel(snap, width)
            training = self._training_panel(snap, panel_width)
            graph_rows = (10 if height >= 36 else 8) if wide else 3
            graph = self._graph_panel(snap, panel_width, rows=graph_rows)
            predictions = self._predictions_panel(snap, wide, column_width)
            activity = self._activity_panel(snap, wide, column_width)
            idle = snap["status"] in ("idle", "stopped", "error")
            action = "start" if snap["paused"] or idle else "stop"
            footer = richlib.Text(
                f"[s] {action} training   [x] stop after current task   [q] quit   ·   Ctrl+C quit   ·   --no-tui for plain logs",
                style="dim",
            )

            layout = richlib.Layout()
            layout.split_column(
                richlib.Layout(header, name="header", size=3),
                richlib.Layout(name="body"),
                richlib.Layout(footer, name="footer", size=1),
            )
            if wide:
                layout["body"].split_row(
                    richlib.Layout(name="left", ratio=1),
                    richlib.Layout(name="right", ratio=1),
                )
                layout["left"].split_column(
                    richlib.Layout(training, name="training", ratio=1),
                    richlib.Layout(graph, name="graph", ratio=2),
                )
                layout["right"].split_column(
                    richlib.Layout(predictions, name="predictions", ratio=1),
                    richlib.Layout(activity, name="activity", ratio=1),
                )
            else:
                layout["body"].split_column(
                    richlib.Layout(training, name="training", ratio=3),
                    richlib.Layout(graph, name="graph", ratio=2),
                    richlib.Layout(predictions, name="predictions", ratio=3),
                    richlib.Layout(activity, name="activity", ratio=2),
                )
            return layout
        except Exception as exc:
            return richlib.Panel(richlib.Text(f"Dashboard render error: {exc}", style="red"), title="CrowdGPT")
