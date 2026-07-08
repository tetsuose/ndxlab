(function (g) {
  "use strict";

  // Mirrors backtest/combined.py dynamic_convexity (TQQQ sleeve) exactly.
  // Signals (n_low/crash/expensive/overheated) are precomputed in Python with
  // no lookahead; this file only moves money. Cross-checked against the
  // Python engine in backtest/test_sim_parity.py.
  //
  // opts (all optional):
  //   kMonths   contributions last only the first kMonths decision days
  //             (monthly = 0 afterwards); mirrors combined.py k_months
  //   lastExtra amount added to the contribution on decision day
  //             i0 + kMonths - 1; mirrors combined.py last_extra
  //   budget    off-strategy cash pool: starts at `budget`, compounds at the
  //             3M t-bill factor (res_factor), each contribution is drawn
  //             from it. Total wealth = strategy portfolio + pool.
  //             JS-only accounting — the Python engine tracks the strategy
  //             portfolio alone, so parity tests compare `vals`, and the
  //             pool path is re-derived independently in the test.
  function runSim(sim, i0, monthly, initial, opts) {
    opts = opts || {};
    var P = sim.params;
    var N = sim.months.length;
    var K = opts.kMonths == null ? null : opts.kMonths;
    var lastExtra = opts.lastExtra || 0;
    var hasPool = opts.budget != null;
    var pool = hasPool ? opts.budget : 0;
    var q = 0, t = 0, res = 0, streak = 0;
    var vals = [], bench = [], ops = [], ledger = [], pools = [];
    var contribFlows = [], contributed = 0;
    var qb = 0;

    for (var i = i0; i < N; i++) {
      if (i > i0) {
        res *= sim.res_factor[i - 1];
        if (hasPool) pool *= sim.res_factor[i - 1];
      }
      var qq = sim.qqq[i], tq = sim.tqqq[i];
      var n = sim.n_low[i];
      streak = (n === 0 && sim.overheated[i] === 1) ? streak + 1 : 0;
      var k = i - i0;
      var m = (K == null || k < K ? monthly : 0)
            + (k === 0 ? initial : 0)
            + (K != null && k === K - 1 ? lastExtra : 0);
      if (m > 0) contribFlows.push([i, -m]);
      contributed += m;
      if (hasPool) pool -= m;
      qb += m / qq;

      var act = "NORMAL", amt = 0;
      if (n >= 2) {
        amt = m + res; t += amt / tq; res = 0; act = "BOTTOM";
      } else if (n === 1) {
        var dep = res * P.mild_deploy;
        q += (m + dep) / qq; res -= dep; act = "MILD"; amt = dep;
      } else if (sim.crash[i] === 1) {
        var got = t * 0.5 * tq; t *= 0.5; res += got;
        q += m / qq; act = "CRASH"; amt = got;
      } else if (sim.expensive[i] === 1) {
        res += m; act = "EXPENSIVE"; amt = m;
      } else if (streak >= P.streak_min) {
        var got2 = t * P.trim * tq; t *= 1 - P.trim; res += got2;
        q += m / qq; act = "OVERHEAT"; amt = got2;
      } else {
        var drip = res * P.drip;
        q += (m + drip) / qq; res -= drip; amt = drip;
      }

      var V = q * qq + t * tq + res;
      var capSell = 0, capOverflow = 0;
      if ((i - i0) % P.roll_m === 0) {
        var sv = t * tq, cap = P.sleeve_cap * V;
        if (sv > cap) {
          var sell = sv - cap; t -= sell / tq; q += sell / qq;
          capSell = sell;
          ops.push({ i: i, act: "SLEEVE_CAP", amt: sell });
        }
      }
      if (res > P.reserve_cap * V) {
        capOverflow = res - P.reserve_cap * V;
        q += capOverflow / qq;
        res = P.reserve_cap * V;
      }

      vals.push(V);
      bench.push(qb * qq);
      if (hasPool) pools.push(pool);
      if (act !== "NORMAL" || (i === i0)) ops.push({ i: i, act: act, amt: amt });
      ledger.push({ i: i, act: act, m: m, amt: amt,
                    capSell: capSell, capOverflow: capOverflow,
                    q: q * qq, t: t * tq, res: res, V: V,
                    pool: hasPool ? pool : 0,
                    W: V + (hasPool ? pool : 0) });
    }

    var last = N - 1;
    var terminal = vals[vals.length - 1];
    var benchTerminal = bench[bench.length - 1];
    var out = {
      i0: i0, vals: vals, bench: bench, ops: ops, ledger: ledger,
      terminal: terminal, benchTerminal: benchTerminal,
      contributed: contributed,
      irr: xirr(contribFlows.concat([[last, terminal]]), sim.months),
      benchIrr: xirr(contribFlows.concat([[last, benchTerminal]]), sim.months),
      mdd: maxDrawdown(vals),
      benchMdd: maxDrawdown(bench),
      alloc: { qqq: q * sim.qqq[last], tqqq: t * sim.tqqq[last], reserve: res },
    };

    if (hasPool) {
      var wealth = vals.map(function (v, j) { return v + pools[j]; });
      var benchWealth = bench.map(function (v, j) { return v + pools[j]; });
      out.pool = pools;
      out.wealth = wealth;
      out.benchWealth = benchWealth;
      out.wealthTerminal = wealth[wealth.length - 1];
      out.benchWealthTerminal = benchWealth[benchWealth.length - 1];
      out.wealthMdd = maxDrawdown(wealth);
      out.benchWealthMdd = maxDrawdown(benchWealth);
      // total-wealth IRR: the whole budget is committed on day one (pool
      // included), so the only external flows are -budget at i0 and the
      // terminal wealth. NaN while the window is a single decision day.
      out.wealthIrr = xirr([[i0, -opts.budget], [last, out.wealthTerminal]], sim.months);
      out.benchWealthIrr = xirr([[i0, -opts.budget], [last, out.benchWealthTerminal]], sim.months);
    }
    return out;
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
