"""Draw the figures of this folder from results.json.

    python charts.py

Needs matplotlib. Writes the PNG files next to this script.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE / "results.json").read_text())

SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FP32, BF16 = "#257de0", "#f47230"
ENGINES = [("crowdgpt-rs", "crowdgpt-rs"), ("pytorch", "PyTorch client"), ("burn", "Burn")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def bar(ax, x, w, h, color):
    """A bar whose corners are softened by a round-joined edge in its own colour."""
    if h > 0:
        ax.bar(x, h, w, align="edge", color=color, edgecolor=color, linewidth=1.6,
               joinstyle="round")


def frame(ax, top, ylabel):
    ax.set_ylim(0, top)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylabel(ylabel)


def title(fig, text, sub):
    fig.text(0.012, 0.975, text, ha="left", va="top", color=INK, fontsize=12.5, weight="bold")
    fig.text(0.012, 0.915, sub, ha="left", va="top", color=INK2, fontsize=10)


def grouped(version, fname, head, sub):
    data = RES[version]
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    fig.subplots_adjust(top=0.78, left=0.1, right=0.98, bottom=0.11)
    top = max(data[k]["fp32"] for k, _ in ENGINES) * 1.2
    frame(ax, top, "tokens per second (higher is better)")
    w, gap = 0.34, 0.03
    for i, (key, _) in enumerate(ENGINES):
        for j, (prec, color) in enumerate((("fp32", FP32), ("bf16", BF16))):
            v = data[key][prec]
            x = i - w - gap / 2 if j == 0 else i + gap / 2
            if v is None:
                ax.text(x + w / 2, top * 0.02, "no bf16\npath", ha="center", va="bottom",
                        color=INK2, fontsize=9)
                continue
            bar(ax, x, w, v, color)
            ax.text(x + w / 2, v + top * 0.012, f"{v:,.0f}", ha="center", va="bottom",
                    color=INK, fontsize=10)
    ax.set_xlim(-0.6, len(ENGINES) - 0.4)
    ax.set_xticks(range(len(ENGINES)), [label for _, label in ENGINES])
    handles = [Rectangle((0, 0), 1, 1, fc=FP32), Rectangle((0, 0), 1, 1, fc=BF16)]
    ax.legend(handles, ["fp32", "bf16, emulated on this card"], loc="upper right",
              frameon=False, labelcolor=INK2, handlelength=1.1)
    title(fig, head, sub)
    fig.savefig(HERE / fname, dpi=160)
    plt.close(fig)


def pair_panels(fname, head, sub, panels, color):
    fig, axs = plt.subplots(1, len(panels), figsize=(7.4, 3.5))
    fig.subplots_adjust(top=0.74, left=0.105, right=0.98, bottom=0.17, wspace=0.35)
    for ax, (ptitle, unit, rows, fmt) in zip(axs, panels):
        top = max(v for _, v in rows) * 1.25
        frame(ax, top, unit)
        for i, (label, v) in enumerate(rows):
            bar(ax, i - 0.28, 0.56, v, color)
            ax.text(i, v + top * 0.015, fmt.format(v), ha="center", va="bottom", color=INK)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_xticks(range(len(rows)), [label for label, _ in rows])
        ax.set_title(ptitle, loc="left", color=INK, fontsize=10.5, pad=10)
    title(fig, head, sub)
    fig.savefig(HERE / fname, dpi=160)
    plt.close(fig)


def flow(fname):
    """How crowdgpt-rs would sit inside the client, next to Burn."""
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.02)
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, head_text, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=SURFACE, ec=edge, lw=1.4))
        ax.text(x + 2, y + h - 2.2, head_text, ha="left", va="top", color=INK, weight="bold")
        ax.text(x + 2, y + h - 7.6, body, ha="left", va="top", color=INK2, fontsize=9.2,
                linespacing=1.45)

    box(1, 4, 33, 40, "Python client (unchanged)",
        "window, dashboard, login\nsigned updates, settings\nengine picker:\n"
        "  cuda / rocm / mps ... (PyTorch)\n  burn-cuda / burn-rocm ...\n  rs-cuda / rs-rocm / rs-metal (new)\n\nstop watcher, log file and OOM\nmessage shared with Burn", AXIS)
    box(61, 26, 38, 18, "crowdgpt-rs run (child process)",
        "token in the environment, --vram-gb\nprints [status] [train] [progress] lines", FP32)
    box(61, 4, 38, 16, "coordinator",
        "same task, upload and cross-check\nendpoints as every other client", AXIS)

    def arrow(x0, y0, x1, y1, text, ty):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, ty, text, ha="center", va="center", color=INK2, fontsize=8.8,
                bbox=dict(fc=SURFACE, ec="none", pad=1))

    arrow(34, 38, 61, 38, "starts it, SIGINT to stop", 40.5)
    arrow(61, 31, 34, 31, "log lines -> GUI events", 28.5)
    arrow(80, 26, 80, 20, "", 0)
    ax.text(81.5, 23, "tasks, deltas", ha="left", va="center", color=INK2, fontsize=8.8)
    fig.text(0.012, 0.975, "The same path Burn already uses", ha="left", va="top", color=INK,
             fontsize=12.5, weight="bold")
    fig.savefig(HERE / fname, dpi=160)
    plt.close(fig)


grouped("v1.7", "v17-throughput.png", "Crowd-v1.7 training speed, same card",
        "real weights, context 4096, 65,536 tokens per update")
grouped("v1.6", "v16-throughput.png", "Crowd-v1.6 training speed, same card",
        "batch 2 x 2048, 131,072 tokens per update")
v17 = RES["v1.7"]
pair_panels("v17-memory.png", "Crowd-v1.7 memory at fp32, same runs",
            "crowdgpt-rs fills spare VRAM on purpose, to keep activations instead of recomputing them",
            [("GPU memory, peak", "GiB", [(lab.replace(" ", "\n"), v17[k]["vramGb"]) for k, lab in ENGINES], "{:.1f} GiB"),
             ("System RAM, peak", "GiB", [(lab.replace(" ", "\n"), v17[k]["ramGb"]) for k, lab in ENGINES], "{:.1f} GiB")],
            FP32)
nb = RES["nativeBf16"]
pair_panels("native-bf16.png", "Crowd-v1.7 with native bf16",
            "500-step task on two Radeon AI PRO R9700s, same data on both (crowdgpt-rs PR #12)",
            [("Training speed", "tokens/s",
              [("crowdgpt-rs", nb["crowdgpt-rs"]["tokPerSec"]), ("PyTorch\nclient", nb["pytorch"]["tokPerSec"])], "{:,.0f}"),
             ("GPU memory, peak", "GiB",
              [("crowdgpt-rs", nb["crowdgpt-rs"]["vramGb"]), ("PyTorch\nclient", nb["pytorch"]["vramGb"])], "{:.1f} GiB")],
            BF16)
flow("engine-path.png")
