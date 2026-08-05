"""Build and execute the reader-facing crash-signal research notebook."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results" / "crash_signal"
REPORT_DIR = ROOT / "reports" / "crash_signal_backtest"
NOTEBOOK_PATH = REPORT_DIR / "crash_signal_backtest.ipynb"


def pct(value: float) -> str:
    return f"{value:.1%}"


def metric(summary: dict, strategy: str, key: str) -> float:
    row = next(item for item in summary["metrics"] if item["strategy"] == strategy)
    return float(row[key])


def build_notebook() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULT_DIR / "summary.json").read_text(encoding="utf-8"))

    buy_cagr = metric(summary, "Buy & Hold", "cagr")
    buy_mdd = metric(summary, "Buy & Hold", "maximum_drawdown")
    multi_cagr = metric(summary, "Multi-factor", "cagr")
    multi_mdd = metric(summary, "Multi-factor", "maximum_drawdown")
    multi_weight = metric(summary, "Multi-factor", "average_equity_weight")
    defensive_at_peak = summary["crash_events_defensive_at_peak"]
    severe_pre_peak = summary["crash_events_severe_alert_within_3m_pre_peak"]
    severe_by_trough = summary["crash_events_severe_alert_by_trough"]
    event_count = summary["crash_event_count"]
    median_avoided = summary["median_loss_avoided_during_crashes"]
    bootstrap = summary["bootstrap"]
    trend_stability = summary["trend_lookback_stability"]
    era_winners = "、".join(
        f"{era}={lookback}个月"
        for era, lookback in trend_stability["era_cagr_winners"].items()
    )

    notebook = nbformat.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }

    notebook["cells"] = [
        nbformat.v4.new_markdown_cell(
            f"""# 美国股灾多因子信号：历史回测

## tl;dr

**研究状态：可分享但需附带限制条件（Share with caveats）。**

- 回测区间：**{summary['backtest_start']} 至 {summary['backtest_end']}**，月频，总收益口径，信号滞后一个月执行。
- 买入持有：CAGR **{pct(buy_cagr)}**，最大回撤 **{pct(buy_mdd)}**。
- 多因子策略：CAGR **{pct(multi_cagr)}**，最大回撤 **{pct(multi_mdd)}**，平均股票仓位 **{pct(multi_weight)}**。
- 市场出现了 **{event_count}** 次月频峰谷跌幅至少 20% 的事件；峰值当月已有轻度防御 **{defensive_at_peak}/{event_count}** 次，峰值前3个月出现重度警报（股票≤50%）仅 **{severe_pre_peak}/{event_count}** 次，至谷底前重度警报 **{severe_by_trough}/{event_count}** 次。
- 事件期中位少亏 **{pct(median_avoided)}**；这主要来自下跌确认后的减仓，不能解释为精确逃顶。
- 12个月分块自助法中，多因子最大回撤改善为正的比例为 **{pct(bootstrap['probability_drawdown_improvement_positive'])}**；CAGR差为正的比例为 **{pct(bootstrap['probability_cagr_difference_positive'])}**。
- 8–12个月趋势规则的全样本CAGR跨度为 **{pct(trend_stability['cagr_range_across_8_to_12'])}**，最大回撤跨度仅 **{pct(trend_stability['maximum_drawdown_range_across_8_to_12'])}**；分时期CAGR赢家为 **{era_winners}**。

这些结果支持“风险状态识别和分级减仓”假设。它们不证明能够预测精确顶部；月频信号会漏掉突然跳空，并会产生误报。"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Context & Methods

### 研究问题

能否把经过研究支持的独立信息渠道组合起来，在保留大部分美国股票上涨敞口的同时，减少大级别回撤？

### 预先定义的六条信号假设

| 因子 | 可检验规则 | 研究依据与角色 |
|---|---|---|
| 价格趋势 | 总收益指数低于10个月均线 | 趋势规则用于确认市场已经转弱；参见 Faber 的战术资产配置研究 |
| 波动率状态 | 12个月实现波动率高于历史扩张75%分位 | 高波动期间降低风险；参见 Moreira & Muir 的波动率管理研究 |
| 信用压力 | Baa–10Y利差高于历史75%分位且3个月继续扩大 | 信用风险溢价能补充收益率曲线；BAA10YM是长历史代理变量 |
| 收益率曲线 | 10Y–3M倒挂，或倒挂后较12个月最低点回升至少50bp | 倒挂提供中期预警，重新陡峭化代表政策/增长预期快速转变 |
| 就业恶化 | 类Sahm指标达到0.30个百分点 | 同步确认实体经济开始恶化；0.30是早于正式0.50门槛的研究假设 |
| 估值脆弱性 | CAPE高于仅用过去数据计算的80%分位 | 估值控制潜在损失幅度，只占1分，不能单独触发深度减仓 |

趋势和信用各2分，其余各1分，总分0–8。分级仓位为100% / 75% / 50% / 25%；没有趋势或信用确认时仓位下限为75%，25%状态要求趋势与信用同时确认。

### Key Assumptions

- 月末观察信号，下一月才改变仓位；换仓成本为每100%换手10个基点。
- 闲置资金获得 Fama–French 数据中的1个月国库券收益。
- 所有分位数只使用过去数据，并至少需要120个月历史。
- NBER日期只用于图表标注和事后解释，不进入策略。
- “股灾月”定义为未来12个月内从当前月累计下跌至少20%；重叠月份使分类指标比事件数量更大。
- 样本中的广义股票标的是 Fama–French 美国价值加权市场总收益，覆盖NYSE、AMEX、NASDAQ，不等同于S&P 500。

### 原始研究链接

- [Fama–French 市场因子定义](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library/f-f_factors.html)
- [美联储：近端远期利差作为领先指标](https://www.federalreserve.gov/econres/feds/the-near-term-forward-yield-spread-as-a-leading-indicator-a-less-distorted-mirror.htm)
- [美联储：信用超额溢价与衰退风险](https://www.federalreserve.gov/econresdata/notes/feds-notes/2016/recession-risk-and-the-excess-bond-premium-20160408.html)
- [NBER：Volatility Managed Portfolios](https://www.nber.org/papers/w22208)
- [SSRN：A Quantitative Approach to Tactical Asset Allocation](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=962461)
- [Robert Shiller 数据说明](https://www.econ.yale.edu/~shiller/data.htm)
"""
        ),
        nbformat.v4.new_code_cell(
            """from pathlib import Path
import json
import sys
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd()
if not (ROOT / "backtest" / "crash_signal_research.py").exists():
    for candidate in ROOT.parents:
        if (candidate / "backtest" / "crash_signal_research.py").exists():
            ROOT = candidate
            break
sys.path.insert(0, str(ROOT))

# This reruns the full cached-data analysis top-to-bottom.
from backtest.crash_signal_research import run_research
summary = run_research()
RESULT_DIR = ROOT / "results" / "crash_signal"
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
print(f"Executed study: {summary['backtest_start']} to {summary['backtest_end']}")"""
        ),
        nbformat.v4.new_markdown_cell(
            """## Data

数据由下载脚本保存到 `data/crash_signal/`，并在 `source_manifest.json` 中记录检索时间、原始网址、覆盖区间和已知限制。下面显示实际使用的数据清单。"""
        ),
        nbformat.v4.new_code_cell(
            """source_manifest = json.loads((ROOT / "data" / "crash_signal" / "source_manifest.json").read_text())
source_table = pd.DataFrame(source_manifest["sources"])[["id", "rows", "start", "end", "path"]]
display(source_table)"""
        ),
        nbformat.v4.new_markdown_cell("### 数据质量与前视偏差检查"),
        nbformat.v4.new_code_cell(
            """quality = pd.read_csv(RESULT_DIR / "data_quality_checks.csv")
display(quality)"""
        ),
        nbformat.v4.new_markdown_cell(
            """最重要的剩余风险是宏观历史修订：失业率使用了发布滞后，却没有逐月ALFRED vintage。信用因子使用长历史Baa利差代理美联储研究中的EBP。两项都在因子剔除检验中单独检查。"""
        ),
        nbformat.v4.new_markdown_cell("## Results\n\n### 策略总体表现"),
        nbformat.v4.new_code_cell(
            """metrics = pd.read_csv(RESULT_DIR / "strategy_metrics.csv", index_col=0)
percent_columns = ["cagr", "annual_volatility", "maximum_drawdown", "worst_month", "worst_12m", "average_equity_weight", "annual_turnover", "defensive_month_share", "down_month_capture", "up_month_capture"]
formatted = metrics.copy()
for column in percent_columns:
    formatted[column] = formatted[column].map(lambda value: f"{value:.1%}")
display(formatted[["cagr", "annual_volatility", "sharpe_vs_cash", "maximum_drawdown", "calmar", "worst_12m", "average_equity_weight", "annual_turnover"]])"""
        ),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULT_DIR / "figures" / "performance_and_drawdown.png"), width=1100, alt="Four strategy wealth and drawdown histories"))"""
        ),
        nbformat.v4.new_markdown_cell(
            """### 8–12个月趋势参数稳定性

所有观察窗使用完全相同的758个月样本、下一月执行和10bp换手成本。稳定性分成四个问题：全样本指标是否形成平台、不同历史阶段是否由同一参数胜出、10年滚动结果是否贴近邻域、相对10个月的差异能否通过分块重抽样保持。"""
        ),
        nbformat.v4.new_code_cell(
            """trend_metrics = pd.read_csv(RESULT_DIR / "trend_lookback_metrics.csv")
trend_view = trend_metrics[["lookback_months", "cagr", "annual_volatility", "sharpe_vs_cash", "maximum_drawdown", "calmar", "annual_turnover", "average_equity_weight", "cagr_rank"]].copy()
for column in ["cagr", "annual_volatility", "maximum_drawdown", "annual_turnover", "average_equity_weight"]:
    trend_view[column] = trend_view[column].map(lambda value: f"{value:.2%}")
display(trend_view)
display(Image(filename=str(RESULT_DIR / "figures" / "trend_lookback_stability.png"), width=1050, alt="CAGR, maximum drawdown, Sharpe ratio, and turnover for 8 through 12 month trend rules"))"""
        ),
        nbformat.v4.new_code_cell(
            """trend_eras = pd.read_csv(RESULT_DIR / "trend_lookback_era_metrics.csv")
era_cagr = trend_eras.pivot(index="era", columns="lookback_months", values="cagr")
display(era_cagr.map(lambda value: f"{value:.2%}"))
display(Image(filename=str(RESULT_DIR / "figures" / "trend_lookback_era_heatmap.png"), width=900, alt="Era CAGR differences for 8 through 12 month trend rules versus 10 months"))

trend_bootstrap = pd.read_csv(RESULT_DIR / "trend_lookback_bootstrap_vs_10m.csv")
display(trend_bootstrap)
display(Image(filename=str(RESULT_DIR / "figures" / "trend_lookback_rolling_ranges.png"), width=1080, alt="Rolling ten-year CAGR and maximum drawdown range across 8 through 12 month trend rules"))"""
        ),
        nbformat.v4.new_markdown_cell(
            """**解释**：回撤结果对8–12个月观察窗相当稳定；收益率和最优排名具有阶段依赖。10个月处于参数邻域中间，是稳健的默认值，但全样本并非最优。11个月相对10个月的CAGR优势在分块自助检验中最一致；该结果仍属于同一样本内比较，不能据此把11个月认定为未来最优。"""
        ),
        nbformat.v4.new_markdown_cell(
            """### 信号历史

风险分数是状态判断，不是顶部日期预测。灰色衰退带属于事后标签。"""
        ),
        nbformat.v4.new_code_cell(
            """display(Image(filename=str(RESULT_DIR / "figures" / "signal_history.png"), width=1100, alt="Composite risk score and model equity weight since 1963"))"""
        ),
        nbformat.v4.new_markdown_cell("### 股灾事件期表现"),
        nbformat.v4.new_code_cell(
            """events = pd.read_csv(RESULT_DIR / "crash_events.csv")
event_view = events[["peak", "trough", "market_drawdown", "Multi-factor_event_return", "loss_avoided_vs_market", "equity_weight_at_peak", "severe_alert_within_3m_pre_peak", "first_severe_alert_date", "severe_alert_lead_months_vs_peak"]].copy()
for column in ["market_drawdown", "Multi-factor_event_return", "loss_avoided_vs_market"]:
    event_view[column] = event_view[column].map(lambda value: f"{value:.1%}")
event_view["equity_weight_at_peak"] = event_view["equity_weight_at_peak"].map(lambda value: f"{value:.0%}")
display(event_view)
display(Image(filename=str(RESULT_DIR / "figures" / "crash_event_comparison.png"), width=1050, alt="Market and multi-factor returns during seven crash events"))"""
        ),
        nbformat.v4.new_markdown_cell("### 风险分数的前瞻区分能力"),
        nbformat.v4.new_code_cell(
            """calibration = pd.read_csv(RESULT_DIR / "score_calibration.csv")
display(calibration)
display(Image(filename=str(RESULT_DIR / "figures" / "score_calibration.png"), width=850, alt="Forward crash-label rate rises across four risk-score bands"))
display(pd.Series(summary["classification"], name="classification_summary").to_frame())"""
        ),
        nbformat.v4.new_markdown_cell(
            """月度分类的精确率和召回率受重叠标签影响，不能解释成一次次独立预测。事件表和组合回撤更接近实际风险管理目标。"""
        ),
        nbformat.v4.new_markdown_cell("### 分时期、因子剔除与稳健性"),
        nbformat.v4.new_code_cell(
            """era = pd.read_csv(RESULT_DIR / "era_metrics.csv")
display(era[["era", "strategy", "cagr", "annual_volatility", "maximum_drawdown", "average_equity_weight"]])

ablation = pd.read_csv(RESULT_DIR / "factor_ablation.csv")
display(ablation[["excluded_factor", "cagr", "annual_volatility", "maximum_drawdown", "average_equity_weight"]])"""
        ),
        nbformat.v4.new_code_cell(
            """sensitivity = pd.read_csv(RESULT_DIR / "parameter_sensitivity.csv")
display(sensitivity[["cagr", "maximum_drawdown", "average_equity_weight"]].describe(percentiles=[0.1, 0.5, 0.9]))
display(Image(filename=str(RESULT_DIR / "figures" / "parameter_grid.png"), width=900, alt="CAGR and maximum drawdown for 81 parameter variants"))

costs = pd.read_csv(RESULT_DIR / "transaction_cost_sensitivity.csv")
display(costs[["transaction_cost_bps", "cagr", "maximum_drawdown", "annual_turnover"]])"""
        ),
        nbformat.v4.new_markdown_cell(
            f"""## Takeaways

1. **事实（本次回测）**：多因子策略把最大回撤从 **{pct(buy_mdd)}** 改善至 **{pct(multi_mdd)}**，平均股票仓位为 **{pct(multi_weight)}**；CAGR从 **{pct(buy_cagr)}** 变为 **{pct(multi_cagr)}**。七次股灾峰值前3个月只有 **{severe_pre_peak}** 次重度警报。
2. **参数稳定性事实**：8–12个月的最大回撤仅相差 **{pct(trend_stability['maximum_drawdown_range_across_8_to_12'])}**，CAGR相差 **{pct(trend_stability['cagr_range_across_8_to_12'])}**；三个时期的最优参数不同，因此10个月应视为邻域中心，而非统计上唯一正确的参数。
3. **推断**：趋势与信用确认共同出现时，降低市场β比依赖倒挂、估值或VIX单一指标更稳健。事件样本仍然很少，无法证明未来同样有效。
4. **PM判断**：这个模型适合作为分级减仓的风险覆盖层，目标是保留股票长期风险溢价，同时削减市场β、信用和流动性共振造成的尾部损失。
5. **保留敞口**：最低仍保留25%股票仓位；因此会继续承受突发跳空、个股风险和模型误报。
6. **约束与取舍**：核心约束是误报和少赚反弹。直接减仓的基差风险低于松散的宏观对冲；本研究没有为期权或信用工具定价。
7. **实施状态**：仅为研究信号。缺少个人/机构组合的NAV、基准、税费、流动性、持仓β和最大损失预算，因此不能给出可执行仓位。

### 下一步验证优先级

- 用 ALFRED 实时vintage重做失业率与宏观因子。
- 用可合法获得的EBP历史替换Baa利差代理。
- 在S&P 500、Nasdaq-100和国际市场做真正的外部样本验证。
- 使用日频指数收盘价和月频宏观数据，检查1987和2020这种月内快速下跌。
- 预先登记阈值后做向前滚动实时跟踪，避免继续调参。"""
        ),
    ]

    nbformat.write(notebook, NOTEBOOK_PATH)
    executed = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    ).execute()
    nbformat.write(executed, NOTEBOOK_PATH)
    return NOTEBOOK_PATH


if __name__ == "__main__":
    print(build_notebook())
