# ndxlab — NASDAQ 指数投资策略量化研究

研究并量化验证投资纳指的各类策略：QQQ / TQQQ / SQQQ 定投、动态仓位框架、期权衍生策略。所有结论必须来自可复跑的回测代码。

**展示站（每月初自动更新一次）**：https://ndxlab.pages.dev
主页展示由公开市场数据驱动的 `Month-End 200-Day SMA` 研究模型：每月最后一个美股交易日收盘后，用当天 QQQ 复权收盘价与截至当天的200个连续交易日简单平均值比较；模型起始时若信号开启，或之后由关闭切换为开启，便在下一个交易日按滑块指定的 QQQ / 三个月国债比例建仓（默认75/25）。信号持续开启时不再平衡，让权重自然漂移；信号关闭时清空QQQ并持有100%短债。页面默认使用 $100k 假设本金，并另列 2026-07 模型起始日的参考情景；数值均为模拟结果，不对应任何真实账户、持仓或交易。入场风险偏好、假设本金与起始月均可调，页面含当前模型信号、模拟操作台账，以及与100% QQQ同口径对比的累计财富曲线。复现审计 / 期权矩阵 / 策略对比等研究内容见下方 `docs/`。浏览器端状态机与 Python 引擎交叉验证（`backtest/test_sim_parity.py`）。数据管线：GitHub Actions（`.github/workflows/track.yml`）每月只在美东时间1日00:17运行一次；交易所日历先解析上月最后一个实际交易日，再刷新数据 → 校验该日QQQ复权收盘价 → 计算月末200D信号 → 回提仓库 → 部署 Cloudflare Pages。手动运行仍可用于补数。

## 当前内容

- **[docs/reproduction.md](docs/reproduction.md)** — 对「三信号动态仓位框架」（Asa @app_sail，2026-06）的完整独立复现与审计。结论：QQQ/TQQQ 定投基线数字准确；三信号策略的头条数字（34% IRR / 119 倍）无法复现，且存在本金口径问题。
- **[docs/options.md](docs/options.md)** — 期权篇：16 种策略（备兑/卖Put/保护Put/领口/尾部对冲/SQQQ 对冲/LEAPS/现金+Call）五起点回测，定价引擎用真实 CBOE BXN 指数校准。核心结论：期权不加 alpha 只重塑分布；给 TQQQ 买尾部保险买不到；「现金+30% ATM Call」是比 TQQQ 形状更好的杠杆。
- **[docs/uso.md](docs/uso.md)** — 独立子任务：USO（美国原油基金）定价模型。USO 只由它当天持有的 NYMEX WTI 期货月份、国债利息和费用决定；用上一交易日官方 NAV 做锚、按持有月份的实时价格同步推算，5 分钟级理论价与成交价之差的标准差 2.2bp。命令行报价：`.venv/bin/python backtest/uso_model.py`。
- `backtest/` — 回测引擎
  - `fetch_data.py` — 下载全部数据（Yahoo、CBOE、FRED、multpl，无需 API key）
  - `data.py` — 数据装配、2010 年前合成 TQQQ 校准、信号计算
  - `strategies.py` — 定投基线 + 三信号策略状态机
  - `metrics.py` — XIRR、最大回撤
  - `run.py` — 五起点全量对比，输出 `results/`
  - `sensitivity.py` — 规则解读的敏感性网格
- `data/` — 缓存的原始数据（提交入库以保证可复现）
- `results/` — 汇总表、逐月事件日志、图表

## 快速开始

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python backtest/fetch_data.py   # 刷新数据（可选，仓库已带缓存）
.venv/bin/python backtest/run.py
```

## 核心复现结果（每月定投 $10k，至 2026-06-30）

| 策略 | 平均 IRR | 平均 MDD | 平均倍数（终值/实际投入） |
|---|---|---|---|
| DCA QQQ | 19.6% | -35.7% | 7.0x |
| DCA TQQQ | 38.4% | -83.9% | 62.7x |
| 三信号（字面规则） | 18.7% | -31.7% | 10.1x |

> 风险提示：本仓库为研究用途，不构成投资建议。杠杆 ETF 的回撤是真实代价。

## Roadmap

- [x] 三信号框架复现与审计
- [x] Cloudflare Pages 结果展示站（https://ndxlab.pages.dev）
- [x] 期权策略矩阵（收益增强 / 保险 / 杠杆替代，BXN 校准）
- [ ] 改进版动态仓位策略（修复死信号、消除本金口径混淆）
- [ ] Workers 实时模型信号 API
