(function (g) {
  "use strict";

  // Mirrors backtest/strategies.py constant_mix exactly — the live plan
  // since 2026-07. Deploy `w` of the budget into QQQ on the first decision
  // day, keep the rest in cash compounding at the 3M t-bill factor
  // (res_factor), rebalance back to `w` on every decision day. No signals,
  // no schedule. Cross-checked against the Python engine in
  // backtest/test_sim_parity.py.
  function runSim(sim, i0, budget, w) {
    var N = sim.months.length;
    var q = w * budget / sim.qqq[i0];   // QQQ shares
    var cash = (1 - w) * budget;        // earns the t-bill factor
    var qb = budget / sim.qqq[i0];      // benchmark: whole budget into QQQ
    var vals = [], bench = [], ledger = [];

    for (var i = i0; i < N; i++) {
      if (i > i0) cash *= sim.res_factor[i - 1];
      var qq = sim.qqq[i];
      var V = q * qq + cash;
      var act = "DEPLOY", amt = w * budget;
      if (i > i0) {
        var trade = w * V - q * qq;     // >0 buy QQQ, <0 sell QQQ
        q += trade / qq;
        cash = (1 - w) * V;
        act = trade >= 0 ? "BUY" : "SELL";
        amt = Math.abs(trade);
      }
      vals.push(V);
      bench.push(qb * qq);
      ledger.push({ i: i, act: act, amt: amt, q: q * qq, cash: cash, V: V });
    }

    var last = N - 1;
    var terminal = vals[vals.length - 1];
    var benchTerminal = bench[bench.length - 1];
    return {
      i0: i0, w: w, vals: vals, bench: bench, ledger: ledger,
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
