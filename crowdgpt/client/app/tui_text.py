"""Text formatting for the terminal dashboard: numbers, durations, bars, charts."""

import math

from crowdgpt.client.app import richlib


def _num_or_none(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _fmt_int(value):
    return f"{int(value):,}" if value else "0"


def _fmt_eta(minutes):
    value = _num_or_none(minutes)
    if value is None or value < 0:
        return "—"
    total = int(round(value * 60))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {mins:02d}m"
    if mins:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def _bar_text(percent, width):
    pct = max(0.0, min(100.0, float(percent or 0.0)))
    usable = max(8, width)
    filled = int(round(usable * pct / 100.0))
    bar = richlib.Text()
    bar.append("█" * filled, style="green")
    bar.append("░" * (usable - filled), style="grey37")
    return bar


def _area_chart(values, width, rows=6):
    """A compact filled loss chart that uses vertical terminal space."""
    if not values:
        return [richlib.Text("—", style="dim")]
    points = list(values)[-max(8, width) :]
    low, high = min(points), max(points)
    span = (high - low) or 1.0
    flat = high == low
    blocks = " ▁▂▃▄▅▆▇█"
    chart = []
    for row in range(rows - 1, -1, -1):
        line = richlib.Text()
        for value in points:
            level = rows * 4 if flat else int(round((value - low) / span * rows * 8))
            cell = max(0, min(8, level - row * 8))
            line.append(blocks[cell], style="green" if cell else "grey19")
        chart.append(line)
    return chart
