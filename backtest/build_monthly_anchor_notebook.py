"""Build and execute the reader-facing monthly-anchor research notebook."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "monthly_anchor"
REPORT_DIR = ROOT / "reports" / "monthly_anchor"
NOTEBOOK_PATH = REPORT_DIR / "monthly_anchor_research.ipynb"


def _pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}%}"


def build_notebook() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))
    study_end = summary["as_of"]
    metrics = pd.read_csv(RESULT_DIR / "anchor_metrics.csv")
    month_end = metrics.loc[metrics["anchor"] == "Month-end"].iloc[0]
    fifth = metrics.loc[metrics["anchor"] == "5th trading day"].iloc[0]
    quarter = metrics.loc[metrics["anchor"] == "Quarter hybrid: third Friday"].iloc[0]
    first = metrics.loc[metrics["anchor"] == "1st trading day"].iloc[0]

    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(
            f"""# QQQ 10个月均线：月频观察日研究

## tl;dr

- **月末仍是最干净的研究基准。** 原论文口径明确、规则简单；本地回测为 CAGR **{_pct(month_end['cagr'])}**、最大回撤 **{_pct(month_end['max_drawdown'])}**、Calmar **{month_end['calmar']:.3f}**。
- **第5个交易日是最稳的候选挑战者。** CAGR **{_pct(fifth['cagr'])}**、最大回撤 **{_pct(fifth['max_drawdown'])}**、Calmar **{fifth['calmar']:.3f}**，退出次数从月末的 **{int(month_end['exits'])}** 次降至 **{int(fifth['exits'])}** 次。年度分块重抽样仍包含负差，证据不足以直接替换生产规则。
- **季度第三个周五混合规则有真实机制。** 仅在3/6/9/12月提前观察，其他月份沿用月末；CAGR **{_pct(quarter['cagr'])}**、最大回撤 **{_pct(quarter['max_drawdown'])}**、Calmar **{quarter['calmar']:.3f}**。其机制来自 Nasdaq-100 季度再平衡，而全月都用第三个周五反而表现较弱。
- **月初收益效应不能直接变成信号日。** QQQ 第一个交易日的平均单日收益为正且较显著，但用第一个交易日观察均线的策略只有 CAGR **{_pct(first['cagr'])}**、最大回撤 **{_pct(first['max_drawdown'])}**。

结论是：保留月末为主规则；把“第5个交易日”和“季度第三个周五混合”作为预先登记的影子策略。财报日不应压缩成一个固定月历日。"""
        ),
        nbformat.v4.new_markdown_cell(
            f"""## Context & Methods

### 研究问题

除月末外，月初、期权到期、季度指数调仓和临近披露窗口，是否能为 QQQ 的10个月均线提供更好的月频观察日？

### 统一策略口径

- 在指定月频锚点收盘后，用最近10个锚点收盘价计算简单均线。
- 信号改变时，于下一交易日收盘成交。
- 风险开启时投入75% QQQ、保留25% 3个月国库券；持有期间不再平衡。
- 风险关闭时清空 QQQ；单边换手成本10bp。
- 共同回测区间为2000-02-01至{study_end}。
- 9个机制候选之外，同时扫描月内30个锚点；该扫描只用于检查参数平台，不能把样本内冠军当成新规则。
"""
        ),
        nbformat.v4.new_code_cell(
            f"""from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / 'backtest' / 'monthly_anchor_research.py').exists():
    for candidate in ROOT.parents:
        if (candidate / 'backtest' / 'monthly_anchor_research.py').exists():
            ROOT = candidate
            break
sys.path.insert(0, str(ROOT / 'backtest'))

from monthly_anchor_research import run_study
summary = run_study(end={study_end!r})
RESULT_DIR = ROOT / 'results' / 'monthly_anchor'
pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 160)
print(f"Executed study: {{summary['backtest_start']}} to {{summary['as_of']}}")"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Data

价格使用项目缓存的 QQQ 股息调整收盘价；现金收益使用 FRED DGS3MO，并按交易日复利。成交量只用于描述特殊日期的交易活跃度，不进入策略。"""
        ),
        nbformat.v4.new_code_cell(
            """quality = pd.read_csv(RESULT_DIR / 'data_quality_checks.csv')
display(quality)
display(json.loads((RESULT_DIR / 'research_manifest.json').read_text()))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 机制候选的收益与回撤

第5个交易日和季度第三个周五混合规则在全样本领先。全月第三个周五、第一个交易日均未改善月末基准。"""
        ),
        nbformat.v4.new_code_cell(
            """metrics = pd.read_csv(RESULT_DIR / 'anchor_metrics.csv')
primary = metrics[metrics['primary']].sort_values('calmar', ascending=False).copy()
view = primary[['anchor','cagr','max_drawdown','calmar','exits','annual_turnover']].copy()
for col in ['cagr','max_drawdown','annual_turnover']:
    view[col] = view[col].map(lambda x: f'{x:.2%}')
display(view)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ordered = primary.sort_values('calmar')
axes[0].barh(ordered['anchor'], ordered['calmar'], color='#3978B8', edgecolor='#183B56')
axes[0].axvline(float(primary.loc[primary.anchor=='Month-end','calmar'].iloc[0]), color='#4D5966', linestyle='--', label='Month-end')
axes[0].set_title('Calmar ratio by monthly anchor')
axes[0].set_xlabel('CAGR / |maximum drawdown|')
axes[0].legend(frameon=False)
axes[0].grid(axis='x', color='#E4E8EC', linewidth=0.8)

axes[1].scatter(primary['max_drawdown'], primary['cagr'], s=65, color='#D9902F', edgecolor='#6D4717')
for row in primary.itertuples():
    axes[1].annotate(row.anchor, (row.max_drawdown, row.cagr), xytext=(4,4), textcoords='offset points', fontsize=8)
axes[1].set_title('CAGR and maximum drawdown')
axes[1].set_xlabel('Maximum drawdown')
axes[1].set_ylabel('CAGR')
axes[1].grid(color='#E4E8EC', linewidth=0.8)
fig.suptitle('QQQ 10-month SMA monthly-anchor comparison, 2000–2026', fontsize=13)
fig.tight_layout()
plt.show()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 参数稳定性与不确定性

分时期排名显示第5个交易日并非每个阶段都第一。年度分块重抽样保留了时间聚集性；所有候选相对月末的90%区间都跨过零，因此结论属于“有希望的候选”，还不是“已证实的替代”。"""
        ),
        nbformat.v4.new_code_cell(
            """stability = pd.read_csv(RESULT_DIR / 'anchor_stability.csv')
display(stability[stability.primary].sort_values('median_rank_average')[['anchor','median_cagr','worst_max_drawdown','median_calmar','minimum_calmar','cagr_wins_vs_month_end','drawdown_wins_vs_month_end','calmar_wins_vs_month_end','median_rank_average']])

fixed = pd.read_csv(RESULT_DIR / 'fixed_period_metrics.csv')
display(fixed.pivot(index='anchor', columns='period', values='calmar'))

bootstrap = pd.read_csv(RESULT_DIR / 'year_block_bootstrap.csv')
display(bootstrap)"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 特殊日自身的收益与成交量

第一个交易日的平均收益较强；第三个周五成交量偏高但平均收益为负。第5个交易日没有独立日历溢价，所以它的策略优势更可能来自减少临界均线附近的误切换。"""
        ),
        nbformat.v4.new_code_cell(
            """events = pd.read_csv(RESULT_DIR / 'calendar_event_stats.csv')
display(events)

profile = pd.read_csv(RESULT_DIR / 'calendar_day_profile.csv')
fig, ax = plt.subplots(figsize=(11, 4.8))
start = profile[profile.side=='start']
ax.bar(start['rank'], start['mean_daily_return'], color='#6B98C6', edgecolor='#183B56')
ax.axhline(0, color='#4D5966', linewidth=1)
ax.set_title('Average QQQ return by trading-day rank from month start')
ax.set_xlabel('Trading-day rank')
ax.set_ylabel('Mean daily return')
ax.grid(axis='y', color='#E4E8EC', linewidth=0.8)
plt.show()"""
        ),
        nbformat.v4.new_markdown_cell(
            """## 大跌事件检查

月频规则无法躲过2020年2月至3月的快速下跌：主要候选在谷底前都没有完成退出。第5个交易日和季度混合规则的长期优势主要来自更少误切换和部分缓慢熊市，并非稳定地更早逃顶。"""
        ),
        nbformat.v4.new_code_cell(
            """crashes = pd.read_csv(RESULT_DIR / 'crash_response.csv')
display(crashes.pivot(index='anchor', columns='event', values='strategy_peak_to_trough'))"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Takeaways

1. **事实**：本地样本中，第5个交易日把 CAGR 提高约0.91个百分点、最大回撤改善约4.0个百分点，同时退出次数由25次降至18次。
2. **事实**：季度第三个周五混合规则取得相近结果；全月第三个周五低于月末基准。
3. **推断**：第5个交易日提供了几天确认时间，减少均线附近误切换；这个解释与更低换手一致，仍需样本外验证。
4. **判断**：生产规则继续使用月末；影子跟踪第5个交易日和季度混合规则12个月，并预先登记比较指标。
5. **排除**：不建立“固定财报日”规则。QQQ 成分股的财报日分散且会变化，必须使用当时已知的逐公司财报日和当时成分权重，才能避免前视偏差。

## Further Questions

- 第5个交易日的优势是否能在 Nasdaq-100 指数、SPY 和国际大盘ETF上复现？
- 使用开盘成交、VWAP或下一交易日开盘，结论是否保持？
- Nasdaq-100 历史调仓规则变化和成分股变更，是否解释季度混合规则的部分优势？

## Caveats and Assumptions

- 30个日期的扫描存在多重检验风险；“第9个交易日”虽是样本内冠军，没有预先机制，不应采用。
- 年度分块重抽样区间跨零，候选相对月末没有达到强统计把握。
- 本研究使用 QQQ 调整收盘价、3个月国库券代理现金和固定10bp换手成本；未计税、滑点差异与个人账户限制。
- 当前 Nasdaq-100 方法文件用于解释现行季度日程，不能保证整个历史区间规则完全相同。

### Primary sources

- [McConnell & Xu: Equity Returns at the Turn of the Month](https://docs.lib.purdue.edu/ciberwp/43/)
- [Nasdaq-100 Index Methodology](https://indexes.nasdaq.com/docs/Methodology_NDX.pdf)
- [SEC Form N-PORT](https://www.sec.gov/files/formn-port.pdf)
- [Agarwal, Gay & Ling: Window Dressing in Mutual Funds](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1804939)
- [Ni, Pearson & Poteshman: Stock Price Clustering on Option Expiration Dates](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=519044)
- [Frazzini & Lamont: The Earnings Announcement Premium and Trading Volume](https://www.nber.org/papers/w13090)
"""
        ),
    ]
    nbformat.write(notebook, NOTEBOOK_PATH)
    executed = NotebookClient(notebook, timeout=900, kernel_name="python3").execute()
    nbformat.write(executed, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    print(build_notebook())
