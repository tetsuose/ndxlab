(function (g) {
  "use strict";

  // Mirrors backtest/combined.py dynamic_convexity (TQQQ sleeve) exactly.
  // Signals (n_low/crash/expensive/overheated) are precomputed in Python with
  // no lookahead; this file only moves money. Cross-checked against the
  // Python engine in backtest/test_sim_parity.py.
  function runSim(sim, i0, monthly, initial) {
    var P = sim.params;
    var N = sim.months.length;
    var q = 0, t = 0, res = 0, streak = 0;
    var vals = [], bench = [], ops = [], flows = [];
    var qb = 0;

    for (var i = i0; i < N; i++) {
      if (i > i0) res *= sim.res_factor[i - 1];
      var qq = sim.qqq[i], tq = sim.tqqq[i];
      var n = sim.n_low[i];
      streak = (n === 0 && sim.overheated[i] === 1) ? streak + 1 : 0;
      var m = monthly + (i === i0 ? initial : 0);
      if (m > 0) flows.push([i, -m]);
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
      if ((i - i0) % P.roll_m === 0) {
        var sv = t * tq, cap = P.sleeve_cap * V;
        if (sv > cap) {
          var sell = sv - cap; t -= sell / tq; q += sell / qq;
          ops.push({ i: i, act: "SLEEVE_CAP", amt: sell });
        }
      }
      if (res > P.reserve_cap * V) {
        q += (res - P.reserve_cap * V) / qq;
        res = P.reserve_cap * V;
      }

      vals.push(V);
      bench.push(qb * qq);
      if (act !== "NORMAL" || (i === i0)) ops.push({ i: i, act: act, amt: amt });
    }

    var last = N - 1;
    var terminal = vals[vals.length - 1];
    flows.push([last, terminal]);
    return {
      i0: i0, vals: vals, bench: bench, ops: ops,
      terminal: terminal, benchTerminal: bench[bench.length - 1],
      contributed: monthly * (N - i0) + initial,
      irr: xirr(flows, sim.months),
      benchIrr: xirr(flowsFor(bench, i0, monthly, initial, sim.months, N), sim.months),
      mdd: maxDrawdown(vals),
      benchMdd: maxDrawdown(bench),
      alloc: { qqq: q * sim.qqq[last], tqqq: t * sim.tqqq[last], reserve: res },
    };
  }

  function flowsFor(series, i0, monthly, initial, months, N) {
    var f = [];
    for (var i = i0; i < N; i++) {
      var m = monthly + (i === i0 ? initial : 0);
      if (m > 0) f.push([i, -m]);
    }
    f.push([N - 1, series[series.length - 1]]);
    return f;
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
