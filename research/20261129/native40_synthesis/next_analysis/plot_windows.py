"""Render measured MS direction and retained-space coverage; no synthetic data."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "school_execution/PREREGISTERED_SKIP_SHADOW.json"


def main():
    data = SOURCE.read_bytes()
    sha = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    assert sha == "239e3527a6fcafad3418a9222bceb49123c7579c"
    rows = json.loads(data)["rows"]
    assert len(rows) == 60
    sources = sorted({r["source"] for r in rows})
    owners = sorted({r["history_owner"] for r in rows})
    styles = {6: ("#0072B2", "o", "Step 6 · high"),
              21: ("#D55E00", "^", "Step 21 · low"),
              32: ("#009E73", "s", "Step 32 · low")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.titlesize": 12, "axes.labelsize": 11,
                         "svg.hashsalt": "ffnds-native40-skip-47ca3100",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.65), sharey=True)
    fig.subplots_adjust(left=.076, right=.98, top=.77, bottom=.29, wspace=.21)
    captures, negative = [], 0
    for row in rows:
        g = row["ms_response_geometry"]
        assert g["decomposition_valid"]
        cosine = g["increment_residual_cosine"]
        capture = 1 - g["span_miss_sq"] / g["hold_error_sq"]
        assert -1 <= cosine <= 1 and -1e-12 <= capture <= 1 + 1e-12
        captures.append(capture)
        negative += cosine < 0
        step = row["step"]
        y = sources.index(row["source"]) + (list(styles).index(step) - 1) * .21 + (owners.index(row["history_owner"]) - 1.5) * .035
        color, marker, _ = styles[step]
        for ax, value in zip(axes, (cosine, capture)):
            ax.scatter(value, y, s=42, color=color, marker=marker,
                       alpha=.86, edgecolor="white", linewidth=.45, zorder=3)
    mean_capture = float(np.mean(captures))
    assert negative == 45
    axes[0].axvspan(-1, 0, color="#B75454", alpha=.06)
    axes[0].axvline(0, color="#555555", linewidth=1)
    axes[0].set(xlim=(-1, 1), xticks=[-1, -.5, 0, .5, 1],
                xlabel=r"Signed cosine  $\langle r,d\rangle/(\|r\|\,\|d\|)$",
                title="(a) 45 of 60 increments point against the residual", ylabel="Source cluster")
    axes[1].axvline(mean_capture, color="#555555", linestyle="--", linewidth=1)
    axes[1].set(xlim=(0, 1), xticks=np.linspace(0, 1, 6),
                xlabel=r"Residual energy captured  $\|\Pi_R r\|^2/\|r\|^2$",
                title=f"(b) Retained rank-2 space: mean capture {100*mean_capture:.2f}%")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set_yticks(range(len(sources)), [s.removeprefix("vbi_") for s in sources])
        ax.set_ylim(len(sources) - .5, -.5)
        ax.grid(axis="x", color="#DEDEDE", linewidth=.6, zorder=0)
        for y in range(len(sources) - 1):
            ax.axhline(y + .5, color="#E6E6E6", linewidth=.6, zorder=0)
    fig.suptitle("Native40: direction and coverage at skipped-step teacher windows", x=.076, y=.94,
                 ha="left", fontsize=16, fontweight="semibold")
    fig.text(.076, .865, r"$r=v_{\mathrm{teacher}}-v_{\mathrm{Hold}}$;  $d=v_{\mathrm{MS}}-v_{\mathrm{Hold}}$;  $R$ is the actual retained response space.",
             fontsize=11, color="#444444")
    handles = [Line2D([], [], color=c, marker=m, linestyle="None", markersize=7, label=label)
               for c, m, label in styles.values()]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.072, .10), ncol=3, frameon=False,
               columnspacing=2)
    fig.text(.076, .056, "Each point is one fixed source × history owner × step. Four owners per step; five independent source clusters.",
             fontsize=9.3, color="#555555")
    fig.text(.076, .023, "Geometry uses precast FP64 responses; points are repeated measurements, not 60 independent sources. Dashed line: source-balanced mean.",
             fontsize=9.3, color="#555555")
    fig.savefig(HERE / "skip_geometry.svg", metadata={"Date": None})
    fig.savefig(HERE / "skip_geometry.png", dpi=180, metadata={"Software": "FFNDS Native40 fixed-window analysis"})
    plt.close(fig)
    print("PASS: plotted all 60 fixed windows; 45 negative cosines; mean capture", mean_capture)


if __name__ == "__main__":
    main()
