"""Draw the training-experiments charts from the CSVs beside this script.

Run from the repository root: uv run --with matplotlib python docs/experiments/plot.py
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
IMAGES = HERE.parent / "images"
GIB_TO_GB = 2**30 / 1e9

MODES = {
    "light": {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e7e7e7",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"]},
    "dark": {"surface": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05"]},
}

CER_RUNS = [
    ("A", "Old recipe"),
    ("C", "+ warm-up, frozen encoder"),
    ("J", "+ dropout off"),
    ("default", "+ lr 1e-6 (default)"),
]
MEMORY_RUNS = [("old-keep", "Cache kept"), ("old-free", "Cache freed each step")]


def read(name: str, value: str) -> dict[str, list[tuple[int, float]]]:
    series = defaultdict(list)
    with open(HERE / name, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            series[row["run"]].append((int(row["step"]), float(row[value])))
    return series


def axes(mode: dict, title: str, ylabel: str):
    figure, axis = plt.subplots(figsize=(8, 4.5), dpi=150)
    figure.patch.set_facecolor(mode["surface"])
    axis.set_facecolor(mode["surface"])
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(mode["grid"])
    axis.tick_params(colors=mode["muted"], labelsize=9)
    axis.grid(axis="y", color=mode["grid"], linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_title(title, loc="left", color=mode["text"], fontsize=12, pad=12)
    axis.set_ylabel(ylabel, color=mode["muted"], fontsize=9)
    axis.set_xlabel("Training step", color=mode["muted"], fontsize=9)
    return figure, axis


def label_ends(axis, mode: dict, ends: list[tuple[float, str]], x: float, gap: float) -> None:
    """Name each line at its right end, nudging labels apart so none overlap."""
    placed = []
    for y, text in sorted(ends):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        axis.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                      fontsize=9, color=mode["text"], annotation_clip=False)


def legend(axis, mode: dict, where: str, **placement) -> None:
    key = axis.legend(loc=where, frameon=False, fontsize=9, **placement)
    for text in key.get_texts():
        text.set_color(mode["text"])


def cer_chart(mode_name: str) -> None:
    mode = MODES[mode_name]
    series = read("held-out-cer.csv", "cer_percent")
    figure, axis = axes(mode, "Held-out character error rate, FLEURS Burmese (97 clips)", "CER (%)")
    stock = series["A"][0][1]
    axis.axhline(stock, color=mode["muted"], linewidth=1, linestyle=(0, (4, 3)))
    axis.annotate(f"Stock v2, {stock:.2f}%", (0, stock), xytext=(4, -12), textcoords="offset points",
                  fontsize=9, color=mode["muted"])
    ends = []
    for (run, label), colour in zip(CER_RUNS, mode["series"]):
        steps, values = zip(*series[run])
        axis.plot(steps, values, color=colour, linewidth=2, marker="o", markersize=4, label=label)
        ends.append((values[-1], f"{values[-1]:.2f}%"))
    label_ends(axis, mode, ends, 300, 0.16)
    legend(axis, mode, "upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    figure.subplots_adjust(bottom=0.26)
    axis.set_xlim(0, 300)
    axis.set_ylim(11, 15)
    figure.subplots_adjust(right=0.9)
    figure.savefig(IMAGES / f"training-held-out-cer-{mode_name}.png", facecolor=mode["surface"])
    plt.close(figure)


def memory_chart(mode_name: str) -> None:
    mode = MODES[mode_name]
    series = read("mps-memory.csv", "driver_gib")
    figure, axis = axes(mode, "MPS driver memory per step, old recipe, --max-memory-gb 24", "Driver memory (GB)")
    axis.axhline(24, color=mode["muted"], linewidth=1, linestyle=(0, (4, 3)))
    axis.annotate("24 GB cap", (0, 24), xytext=(4, 4), textcoords="offset points", fontsize=9, color=mode["muted"])
    for (run, label), colour in zip(MEMORY_RUNS, mode["series"]):
        steps, values = zip(*series[run])
        gigabytes = [value * GIB_TO_GB for value in values]
        axis.plot(steps, gigabytes, color=colour, linewidth=2, marker="o", markersize=4, label=label)
    legend(axis, mode, "center right")
    axis.annotate("stopped: cap reached", (7, 24), xytext=(6, -14), textcoords="offset points",
                  fontsize=9, color=mode["muted"])
    axis.set_xlim(0, 75)
    axis.set_ylim(0, 28)
    figure.savefig(IMAGES / f"training-mps-memory-{mode_name}.png", facecolor=mode["surface"])
    plt.close(figure)


if __name__ == "__main__":
    for name in MODES:
        cer_chart(name)
        memory_chart(name)
