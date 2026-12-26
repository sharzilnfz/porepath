"""Generate publication-grade PNG figures from benchmark CSV files."""

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent

PALETTE = {
    "blood-native": "#14b8a6",
    "adaptive": "#06b6d4",
    "recompute": "#38bdf8",
    "selective": "#3b82f6",
    "metal": "#f59e0b",
    "hybrid": "#ec4899",
    "compressed": "#8b5cf6",
    "reference": "#ef4444",
    "packed-all": "#64748b",
    "all-runs": "#94a3b8",
}

# Verified full-volume 537M Berea standalone measurements (outside CSV sweep).
FULL_BEREA_PHASES_MS = {
    "scan_s": 152.7,
    "stitch_s": 4.0,
    "render_s": 27.8,
    "write_s": 152.5,
}

# Historical pre-hillclimb vs post-hillclimb medians from .audit/decision.tsv.
HILLCLIMB_SNAPSHOT = [
    ("Fontainebleau\n(Py->Blood 1-bit)", 71.0, 4.20),
    ("Berea128\n(Py->Blood 1-bit)", 281.0, 11.04),
    ("Berea128\n(Py->Metal H6 1-bit)", 281.0, 8.06),
    ("Berea 537M\n(Old Metal->Blood 1-bit)", 4535.0, 87.52),
    ("Berea 537M\n(Old Metal->Metal H6 GPU)", 4535.0, 60.73),
]


def load_csv(results_dir: Path, name: str) -> list[dict]:
    path = results_dir / name
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def group_stats(rows: list[dict], method: str, workers: int | None = None):
    sub = [
        r
        for r in rows
        if r["method"] == method and (workers is None or int(r["workers"]) == workers)
    ]
    if not sub:
        return None
    secs = [float(r["seconds"]) * 1000.0 for r in sub]
    rss = [float(r["peak_rss_mb"]) for r in sub if r.get("peak_rss_mb")]
    ret = [
        int(float(r["retained_run_bytes"]))
        for r in sub
        if r.get("retained_run_bytes") not in (None, "")
    ]
    phases = {}
    for k in ("scan_s", "stitch_s", "render_s", "write_s"):
        vals = [float(r[k]) * 1000.0 for r in sub if r.get(k) not in (None, "")]
        phases[k] = statistics.median(vals) if vals else 0.0
    return {
        "ms": statistics.median(secs),
        "ms_min": min(secs),
        "ms_max": max(secs),
        "rss": statistics.median(rss) if rss else 0.0,
        "ret_b": statistics.median(ret) if ret else None,
        "phases": phases,
    }


def setup_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#111c32",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "grid.color": "#1e293b",
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def fig1_storage(results_dir: Path, figures_dir: Path):
    datasets = [
        ("Fontainebleau\n(300x288^2)", load_csv(results_dir, "font.csv")),
        ("Berea crop\n(128x724^2)", load_csv(results_dir, "berea.csv")),
        ("Fragmented\n(96^3 control)", load_csv(results_dir, "fragmented.csv")),
    ]
    methods = [
        ("selective", "Selective (Py+LZ4)"),
        ("blood-native", "Blood Native"),
        ("adaptive", "Adaptive (Blood)"),
        ("packed-all", "Packed-All (LZ4)"),
        ("compressed", "Dense Labels (LZ4)"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(datasets))
    width = 0.15
    for idx, (m, label) in enumerate(methods):
        vals = []
        raw_kbs = []
        for _, rows in datasets:
            st = group_stats(rows, m, 4) or group_stats(rows, m, 1)
            kb = (st["ret_b"] / 1024.0) if (st and st["ret_b"] is not None) else 0.0
            raw_kbs.append(kb)
            vals.append(max(kb, 0.5) if kb == 0 else kb)
        offset = (idx - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width, label=label, color=PALETTE[m], edgecolor="#0f172a"
        )
        for bar, raw_kb in zip(bars, raw_kbs):
            txt = (
                "0 B"
                if raw_kb == 0
                else (f"{raw_kb/1024:.1f}M" if raw_kb >= 1024 else f"{raw_kb:.0f}K")
            )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.12,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#cbd5e1",
            )
    ax.set_yscale("log")
    ax.set_ylabel("Retained Inter-Pass Payload (KiB, log scale)")
    ax.set_title(
        "Retained Inter-Pass Label Storage Across Connected vs Fragmented Volumes"
    )
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in datasets])
    ax.set_ylim(0.3, 60000)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize=8.2,
    )
    fig.savefig(figures_dir / "fig1_storage_compression.png")
    plt.close(fig)


def fig2_runtime_rss(results_dir: Path, figures_dir: Path):
    datasets = [
        ("Fontainebleau (24.9M vox)", load_csv(results_dir, "font.csv")),
        ("Berea Crop (67.1M vox)", load_csv(results_dir, "berea.csv")),
        ("Fragmented (0.88M vox)", load_csv(results_dir, "fragmented.csv")),
    ]
    order = [
        ("blood-native", 4, "Blood Native (4w)"),
        ("adaptive", 4, "Adaptive (4w)"),
        ("recompute", 4, "Recompute (4w)"),
        ("selective", 4, "Py Selective (4w)"),
        ("metal", 1, "Metal GPU"),
        ("hybrid", 4, "Hybrid CPU+GPU"),
        ("compressed", 4, "Dense LZ4 (4w)"),
        ("reference", 1, "cc3d Reference"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharey=True)
    y = np.arange(len(order))
    for col, (title, rows) in enumerate(datasets):
        ax_t, ax_m = axes[0, col], axes[1, col]
        meds, lo, hi, rss, colors = [], [], [], [], []
        for m, w, _ in order:
            st = group_stats(rows, m, w)
            if st:
                meds.append(st["ms"])
                lo.append(st["ms"] - st["ms_min"])
                hi.append(st["ms_max"] - st["ms"])
                rss.append(st["rss"])
            else:
                meds.append(0)
                lo.append(0)
                hi.append(0)
                rss.append(0)
            colors.append(PALETTE[m])
        ax_t.barh(y, meds, xerr=[lo, hi], color=colors, capsize=2.5, ecolor="#cbd5e1")
        ax_t.set_title(title)
        ax_t.set_xlabel("Median Runtime (ms, [min..max])")
        ax_t.grid(axis="x", alpha=0.5)
        peak_x = max((m + h for m, h in zip(meds, hi)), default=1.0) or 1.0
        for yi, val, h in zip(y, meds, hi):
            ax_t.text(val + h + peak_x * 0.02, yi, f"{val:.1f}", va="center", fontsize=8)
        ax_t.set_xlim(0, peak_x * 1.22)

        ax_m.barh(y, rss, color=colors)
        ax_m.set_xlabel("Median Peak Tree RSS (MiB)")
        ax_m.grid(axis="x", alpha=0.5)
        peak_r = max(rss, default=1.0) or 1.0
        for yi, val in zip(y, rss):
            ax_m.text(val + peak_r * 0.02, yi, f"{val:.0f}", va="center", fontsize=8)
        ax_m.set_xlim(0, peak_r * 1.24)
        if col == 0:
            ax_t.set_yticks(y)
            ax_t.set_yticklabels([o[2] for o in order])
            ax_m.set_yticks(y)
            ax_m.set_yticklabels([o[2] for o in order])
    axes[0, 0].invert_yaxis()
    fig.suptitle(
        "End-to-End Runtime and Memory Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_runtime_and_rss.png")
    plt.close(fig)


def fig3_scaling(results_dir: Path, figures_dir: Path):
    cores = load_csv(results_dir, "font_cores.csv")
    w1 = load_csv(results_dir, "weak1.csv")
    w2 = load_csv(results_dir, "weak2.csv")
    w4 = load_csv(results_dir, "weak4.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ws = [1, 2, 4, 6, 8]
    for m, label, marker in [
        ("blood-native", "Blood Native", "o"),
        ("selective", "Python Selective", "s"),
    ]:
        base = group_stats(cores, m, 1)
        if not base:
            continue
        pts = [(w, base["ms"] / st["ms"]) for w in ws if (st := group_stats(cores, m, w))]
        if not pts:
            continue
        px, py = zip(*pts)
        ax1.plot(px, py, marker=marker, lw=2.2, color=PALETTE[m], label=label)
        for w, s in pts:
            ax1.annotate(
                f"{s:.2f}x",
                (w, s),
                textcoords="offset points",
                xytext=(0, -14 if m == "blood-native" else 8),
                ha="center",
                fontsize=8,
                color=PALETTE[m],
            )
    ax1.axvline(4, color="#f59e0b", ls=":", lw=1.5, label="M1 4 P-core boundary")
    ax1.plot(ws, ws, "--", color="#475569", lw=1.2, label="Ideal linear")
    ax1.set_title("Strong Scaling & P-Core/E-Core Knee (Fontainebleau)")
    ax1.set_xlabel("Worker Threads")
    ax1.set_ylabel("Speedup (T1 / Tp)")
    ax1.set_xticks(ws)
    ax1.set_ylim(0.5, 5.2)
    ax1.grid(True, alpha=0.5)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    x = np.arange(3)
    width = 0.34
    max_bar = 10.0
    for idx, (m, label) in enumerate(
        [("blood-native", "Blood Native"), ("selective", "Python Selective")]
    ):
        stats = [
            group_stats(w1, m, 1),
            group_stats(w2, m, 2),
            group_stats(w4, m, 4),
        ]
        if not all(stats):
            continue
        vals = [st["ms"] for st in stats]
        max_bar = max(max_bar, max(vals))
        eff = [vals[0] / v * 100.0 for v in vals]
        bars = ax2.bar(
            x + (idx - 0.5) * width, vals, width, label=label, color=PALETTE[m]
        )
        for b, v, e in zip(bars, vals, eff):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + max_bar * 0.025,
                f"{v:.1f} ms\n({e:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_title("Weak Scaling (Fixed 32x724x724 Berea Slab per Worker)")
    ax2.set_xlabel("Workers & Slabs")
    ax2.set_ylabel("Median Runtime (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [
            "1w / 1 slab\n(16.8M vox)",
            "2w / 2 slabs\n(33.5M vox)",
            "4w / 4 slabs\n(67.1M vox)",
        ]
    )
    ax2.set_ylim(0, max_bar * 1.24)
    ax2.grid(axis="y", alpha=0.5)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_strong_weak_scaling.png")
    plt.close(fig)


def fig4_depth(results_dir: Path, figures_dir: Path):
    depths = [8, 16, 32, 64, 128]
    bn_ms, sel_ms, bn_ret, valid_depths = [], [], [], []
    for d in depths:
        rows = load_csv(results_dir, f"berea_depth{d}.csv")
        bn = group_stats(rows, "blood-native", 4)
        sel = group_stats(rows, "selective", 4)
        if bn and sel and bn["ret_b"] is not None:
            valid_depths.append(d)
            bn_ms.append(bn["ms"])
            sel_ms.append(sel["ms"])
            bn_ret.append(bn["ret_b"] / 1_048_576.0)
    if not valid_depths:
        return
    fig, ax1 = plt.subplots(figsize=(8.8, 4.5))
    x = np.arange(len(valid_depths))
    ax1.plot(
        x, bn_ms, "o-", lw=2.3, color=PALETTE["blood-native"], label="Blood Native runtime (ms)"
    )
    ax1.plot(
        x, sel_ms, "s-", lw=2.0, color=PALETTE["selective"], label="Python Selective runtime (ms)"
    )
    ax1.set_ylabel("Median Runtime at 4 Workers (ms)")
    ax1.set_xlabel("Slab Depth (Z slices per slab; Berea128 = 128 slices total)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"d={d}\n({128//d} {'slab' if 128//d == 1 else 'slabs'})" for d in valid_depths]
    )
    ax1.grid(True, alpha=0.5)

    ax2 = ax1.twinx()
    ax2.bar(
        x, bn_ret, width=0.35, alpha=0.28, color="#f59e0b", label="Retained payload (MiB)"
    )
    ax2.set_ylabel("Retained Run Payload (MiB)", color="#f59e0b")
    ax2.tick_params(axis="y", labelcolor="#f59e0b")
    ax1.set_title("Granularity Tradeoff: Parallelism vs Retained Storage on Berea128")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2, labels1 + labels2, frameon=False, loc="upper center", fontsize=8.5
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_depth_granularity.png")
    plt.close(fig)


def fig5_phases(results_dir: Path, figures_dir: Path):
    items = []
    for label, csv_name in [
        ("Fontainebleau\n(24.9M vox)", "font.csv"),
        ("Berea128\n(67.1M vox)", "berea.csv"),
        ("Fragmented\n(0.88M vox)", "fragmented.csv"),
    ]:
        st = group_stats(load_csv(results_dir, csv_name), "blood-native", 4)
        if st:
            items.append((label, st["phases"]))
    items.append(("Full Berea\n(537M vox)", FULL_BEREA_PHASES_MS))

    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    y = np.arange(len(items))
    keys = [
        ("scan_s", "Pass 1: Parallel SIMD Scan", "#14b8a6"),
        ("stitch_s", "Boundary Stitch & Resolve", "#f59e0b"),
        ("render_s", "Pass 2: Selective Render", "#3b82f6"),
        ("write_s", "Parallel Output Write", "#8b5cf6"),
    ]
    left = np.zeros(len(items))
    totals = [sum(d[1].values()) for d in items]
    for k, label, color in keys:
        pcts = [d[1][k] / t * 100.0 if t > 0 else 0.0 for d, t in zip(items, totals)]
        ax.barh(y, pcts, left=left, color=color, label=label, height=0.55)
        for yi, p, lft in zip(y, pcts, left):
            if p >= 9.0:
                ax.text(
                    lft + p / 2,
                    yi,
                    f"{p:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#0f172a",
                    fontweight="bold",
                )
        left += np.array(pcts)
    for yi, t in zip(y, totals):
        ax.text(101.5, yi, f"{t:.1f} ms", va="center", fontsize=8.5, color="#e2e8f0")
    ax.set_yticks(y)
    ax.set_yticklabels([d[0] for d in items])
    ax.set_xlim(0, 118)
    ax.set_xlabel("Share of Internal Engine Time (%)")
    ax.set_title("Per-Phase Time Breakdown in Native Multithreaded Blood Engine (4 Workers)")
    ax.legend(
        frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.48, -0.28), fontsize=8.5
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_phase_breakdown.png")
    plt.close(fig)


def fig6_hillclimb(figures_dir: Path):
    labels, before, after = zip(*HILLCLIMB_SNAPSHOT)
    speedups = [b / a for b, a in zip(before, after)]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, before, w, label="Before Hillclimb", color="#475569")
    bars = ax.bar(x + w / 2, after, w, label="After Hillclimb", color="#14b8a6")
    for b, sp in zip(bars, speedups):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() * 1.18,
            f"{sp:.1f}x faster",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#5eead4",
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylabel("Median Solve Time (ms, log scale)")
    ax.set_title("Hillclimb Impact: Historical Before vs After Optimization (SHA-256 Verified)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(1, 12000)
    ax.grid(axis="y", alpha=0.5)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig6_hillclimb_progression.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Directory containing benchmark CSV files (default: results/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output figure directory (default: <results-dir>/figures)",
    )
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    figures_dir = (args.out_dir or (results_dir / "figures")).resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig1_storage(results_dir, figures_dir)
    fig2_runtime_rss(results_dir, figures_dir)
    fig3_scaling(results_dir, figures_dir)
    fig4_depth(results_dir, figures_dir)
    fig5_phases(results_dir, figures_dir)
    fig6_hillclimb(figures_dir)
    print(f"Generated figures in {figures_dir}")


if __name__ == "__main__":
    main()
