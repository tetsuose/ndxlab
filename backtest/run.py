"""Run the full five-start comparison and write results/ artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import build_master
from strategies import Params, Result, dca, three_signal

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

STARTS = ["2000-01-01", "2005-01-01", "2010-01-01", "2015-01-01", "2020-01-01"]
END = "2026-06-30"


def main() -> None:
    df, diag = build_master(end=END)
    print("synthetic TQQQ calibration:", json.dumps(diag, indent=2))

    rows = []
    curves: dict[str, dict[str, pd.Series]] = {}
    for start in STARTS:
        year = start[:4]
        r_qqq = dca(df, "qqq", start, END)
        r_tqqq = dca(df, "tqqq", start, END)
        r_sig = three_signal(df, start, END, Params())
        r_sig.events.to_csv(RESULTS / f"events_{year}.csv")

        curves[year] = {"QQQ": r_qqq.values, "TQQQ": r_tqqq.values, "三信号": r_sig.values}

        for r in (r_qqq, r_tqqq, r_sig):
            m = r.metrics()
            m["vs_qqq"] = r.terminal / r_qqq.terminal
            rows.append(m)
            print(f"{year} {m['strategy']:>10}: IRR {m['irr_pct']:6.2f}%  MDD {m['mdd_pct']:7.2f}%  "
                  f"terminal ${m['terminal']:>14,.0f}  contrib ${m['contributions']:>11,.0f}  "
                  f"multiple {m['multiple']:6.2f}x  vs QQQ {m['vs_qqq']:6.2f}x")

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "summary.csv", index=False)

    avg = summary.groupby("strategy")[["irr_pct", "mdd_pct", "multiple", "vs_qqq"]].mean()
    print("\n=== averages across the five starts ===")
    print(avg.round(2))
    avg.to_csv(RESULTS / "summary_avg.csv")

    with open(RESULTS / "calibration.json", "w") as f:
        json.dump(diag, f, indent=2)

    plot(curves)


def plot(curves: dict[str, dict[str, pd.Series]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # pick a CJK-capable font if present so strategy labels render
    for name in ("Hiragino Sans GB", "PingFang SC", "Arial Unicode MS"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break

    fig, axes = plt.subplots(len(curves), 1, figsize=(11, 4 * len(curves)), sharex=False)
    for ax, (year, series) in zip(axes, curves.items()):
        for label, s in series.items():
            ax.plot(s.index, s.values, label=label, linewidth=1.0)
        ax.set_yscale("log")
        ax.set_title(f"起点 {year}: 组合总值（对数轴, 每月定投 $10k）")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "curves.png", dpi=110)
    print(f"\nwrote {RESULTS}/curves.png")


if __name__ == "__main__":
    main()
