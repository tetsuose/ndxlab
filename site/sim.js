(function (g) {
  "use strict";

  // Mirrors the Python fixed-mix and 10-month-trend engines. Fixed mix
  // rebalances to `w` every month. Trend rebalances to `w` while the signal
  // is on and to zero QQQ while it is off. Cash compounds at the 3M t-bill
  // factor (res_factor). Cross-checked in backtest/test_sim_parity.py.
  function runSim(sim, i0, budget, w, strategy) {
    strategy = strategy || "fixed";
    var isTrend = strategy === "trend10";
    if (!(w >= 0 && w <= 1)) throw new Error("equity weight must be between 0 and 1");
    if (isTrend && (!sim.trend10 || sim.trend10.length !== sim.months.length)) {
      throw new Error("10-month SMA signal data are unavailable");
    }
    var N = sim.months.length;
    var q = isTrend ? 0 : w * budget / sim.qqq[i0];
    var cash = isTrend ? budget : (1 - w) * budget;
    var qb = budget / sim.qqq[i0];      // benchmark: whole budget into QQQ
    var vals = [], bench = [], ledger = [];
    var previousTarget = null;

    for (var i = i0; i < N; i++) {
      if (i > i0) cash *= sim.res_factor[i - 1];
      var qq = sim.qqq[i];
      var V = q * qq + cash;
      var act, amt, cost = 0, targetWeight;
      if (isTrend) {
        targetWeight = sim.trend10[i] ? w : 0;
        var currentWeight = V > 0 ? q * qq / V : 0;
        var turnover = previousTarget === null ? 0 : Math.abs(targetWeight - currentWeight);
        cost = V * turnover * ((sim.params && sim.params.trend_cost_bps) || 10) / 10000;
        var netV = V - cost;
        var trade = targetWeight * netV - q * qq;
        q = targetWeight * netV / qq;
        cash = (1 - targetWeight) * netV;
        if (previousTarget === null) act = targetWeight ? "TREND_DEPLOY_QQQ" : "TREND_DEPLOY_CASH";
        else if (targetWeight !== previousTarget) act = targetWeight ? "TREND_ENTER" : "TREND_EXIT";
        else act = targetWeight ? "TREND_HOLD_QQQ" : "TREND_HOLD_CASH";
        previousTarget = targetWeight;
        amt = Math.abs(trade);
        V = netV;
      } else {
        targetWeight = w;
        act = "DEPLOY";
        amt = w * budget;
        if (i > i0) {
          var fixedTrade = w * V - q * qq; // >0 buy QQQ, <0 sell QQQ
          q += fixedTrade / qq;
          cash = (1 - w) * V;
          act = fixedTrade >= 0 ? "BUY" : "SELL";
          amt = Math.abs(fixedTrade);
        }
      }
      vals.push(V);
      bench.push(qb * qq);
      ledger.push({
        i: i, act: act, amt: amt, cost: cost, q: q * qq, cash: cash,
        V: V, targetWeight: targetWeight,
      });
    }

    var last = N - 1;
    var terminal = vals[vals.length - 1];
    var benchTerminal = bench[bench.length - 1];
    return {
      i0: i0, w: w, strategy: strategy, vals: vals, bench: bench, ledger: ledger,
      terminal: terminal, benchTerminal: benchTerminal,
      irr: xirr([[i0, -budget], [last, terminal]], sim.months),
      benchIrr: xirr([[i0, -budget], [last, benchTerminal]], sim.months),
      mdd: maxDrawdown(vals),
      benchMdd: maxDrawdown(bench),
      alloc: { qqq: q * sim.qqq[last], cash: cash },
    };
  }

  function maxDrawdown(vals) {
    var peak = -Infinity, mdd = 0;
    for (var i = 0; i < vals.length; i++) {
      if (vals[i] > peak) peak = vals[i];
      var dd = vals[i] / peak - 1;
      if (dd < mdd) mdd = dd;
    }
    return mdd;
  }

  function xirr(flows, months) {
    var t0 = Date.parse(months[flows[0][0]]);
    var yrs = flows.map(function (f) {
      return [(Date.parse(months[f[0]]) - t0) / 31557600000, f[1]];
    });
    var span = Math.max.apply(null, yrs.map(function (a) { return a[0]; }));
    if (span <= 0) return NaN; // all flows on one day: annualization undefined
    function npv(r) {
      var s = 0;
      for (var i = 0; i < yrs.length; i++) s += yrs[i][1] / Math.pow(1 + r, yrs[i][0]);
      return s;
    }
    var lo = -0.9999, hi = 100, flo = npv(lo);
    if (flo * npv(hi) > 0) return NaN;
    for (var k = 0; k < 200; k++) {
      var mid = (lo + hi) / 2, fm = npv(mid);
      if (Math.abs(fm) < 1e-7) return mid;
      if (flo * fm < 0) { hi = mid; } else { lo = mid; flo = fm; }
    }
    return (lo + hi) / 2;
  }

  g.ndxSim = { runSim: runSim };
  if (typeof module !== "undefined" && module.exports) module.exports = { runSim: runSim };
})(typeof window !== "undefined" ? window : globalThis);
