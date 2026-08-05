"""Build the source-backed figures used in the Chinese X article."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "crash_signal" / "monthly_backtest.csv"
FONT_PATH = Path("/Library/Fonts/Arial Unicode.ttf")

BG = "#f7f4ed"
INK = "#181815"
MUTED = "#68665f"
GRID = "#dedbd1"
HOLD = "#92999f"
TREND = "#cf6945"


def main() -> None:
    frame = pd.read_csv(DATA, parse_dates=["date"])
    frame = frame.dropna(
        subset=[
            "buy_hold_wealth",
            "trend_only_wealth",
            "buy_hold_return",
            "trend_only_return",
        ]
    ).copy()

    font = fm.FontProperties(fname=str(FONT_PATH))
    bold = fm.FontProperties(fname=str(FONT_PATH), weight="bold")
    plt.rcParams.update(
        {
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.edgecolor": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.unicode_minus": False,
        }
    )

    fig = plt.figure(figsize=(18, 10.125), dpi=160)
    grid = fig.add_gridspec(
        2,
        1,
        height_ratios=[2.1, 1],
        left=0.075,
        right=0.965,
        top=0.72,
        bottom=0.105,
        hspace=0.12,
    )
    wealth_ax = fig.add_subplot(grid[0])
    drawdown_ax = fig.add_subplot(grid[1], sharex=wealth_ax)

    fig.text(
        0.075,
        0.93,
        "一个月只看一次：最大回撤 50.31% → 24.48%",
        color=INK,
        fontsize=35,
        fontproperties=bold,
    )
    fig.text(
        0.075,
        0.885,
        "广义美国股票总回报，1963-05—2026-06；月末信号在下月执行；每 100% 换手计 0.10% 成本",
        color=MUTED,
        fontsize=16,
        fontproperties=font,
    )

    stats = [
        ("年化收益", "10.85% → 10.04%"),
        ("最大回撤", "50.31% → 24.48%"),
        ("Calmar 比率", "0.216 → 0.410"),
        ("平均股票仓位", "100% → 75.2%"),
    ]
    for idx, (label, value) in enumerate(stats):
        x = 0.075 + idx * 0.222
        fig.text(x, 0.817, label, color=MUTED, fontsize=12, fontproperties=font)
        fig.text(x, 0.775, value, color=INK, fontsize=21, fontproperties=bold)

    dates = frame["date"]
    wealth_ax.plot(
        dates,
        frame["buy_hold_wealth"],
        color=HOLD,
        linewidth=2.7,
        label="买入并持有",
    )
    wealth_ax.plot(
        dates,
        frame["trend_only_wealth"],
        color=TREND,
        linewidth=2.8,
        label="10 个月趋势规则",
    )
    wealth_ax.set_yscale("log")
    wealth_ax.yaxis.set_major_locator(LogLocator(base=10))
    wealth_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    wealth_ax.grid(axis="y", color=GRID, linewidth=0.9)
    wealth_ax.spines[["top", "right"]].set_visible(False)
    wealth_ax.tick_params(axis="x", labelbottom=False)
    wealth_ax.tick_params(axis="both", labelsize=12)
    wealth_ax.set_ylabel("1 元增长到", color=MUTED, fontsize=13, fontproperties=font)
    legend = wealth_ax.legend(
        loc="upper left", frameon=False, ncol=2, fontsize=13, handlelength=2.6
    )
    for text in legend.get_texts():
        text.set_fontproperties(font)

    for series, color, offset in [
        ("buy_hold_wealth", HOLD, 1.12),
        ("trend_only_wealth", TREND, 0.88),
    ]:
        value = float(frame[series].iloc[-1])
        wealth_ax.text(
            dates.iloc[-1],
            value * offset,
            f" {value:.1f}×",
            color=color,
            fontsize=13,
            va="center",
            fontproperties=bold,
        )

    for wealth_column, color, label in [
        ("buy_hold_wealth", HOLD, "买入并持有"),
        ("trend_only_wealth", TREND, "10 个月趋势规则"),
    ]:
        wealth = frame[wealth_column]
        drawdown = wealth / wealth.cummax() - 1
        drawdown_ax.plot(dates, drawdown * 100, color=color, linewidth=2.1, label=label)
        drawdown_ax.fill_between(dates, drawdown * 100, 0, color=color, alpha=0.07)

    drawdown_ax.axhline(0, color=GRID, linewidth=0.9)
    drawdown_ax.grid(axis="y", color=GRID, linewidth=0.9)
    drawdown_ax.spines[["top", "right"]].set_visible(False)
    drawdown_ax.tick_params(axis="both", labelsize=12)
    drawdown_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}%"))
    drawdown_ax.xaxis.set_major_locator(mdates.YearLocator(10))
    drawdown_ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    drawdown_ax.set_ylabel("回撤", color=MUTED, fontsize=13, fontproperties=font)

    fig.text(
        0.075,
        0.038,
        "事实边界：终值财富 668.8× → 421.0×。接近翻倍的是 Calmar 比率，即年化收益 ÷ 最大回撤。历史回测不代表未来。",
        color=MUTED,
        fontsize=13,
        fontproperties=font,
    )
    fig.text(
        0.965,
        0.038,
        "数据：Kenneth French Data Library；复现：ndxlab",
        color=MUTED,
        fontsize=11,
        ha="right",
        fontproperties=font,
    )

    output = OUT / "trend-rule-1963-2026.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
