#!/usr/bin/env python3
"""Bangladesh bored-pile static load test interpretation (synthetic data).

Four standard textbook interpretation methods are applied to the SAME
load-settlement curve so their disagreement is visible:

  * Chin-Kondner hyperbolic extrapolation
  * Davisson offset limit
  * De Beer log-log yield (two-line fit)
  * Settlement criterion: load at settlement = 10% of pile diameter

plus the load at a user-chosen service settlement, an early-stop backtest
(what would the answer have been if the test had stopped at 50/65/80% of
the maximum load?), a seeded Monte Carlo over settlement-reading noise,
one-at-a-time sensitivity, and basic data-quality checks.

ALL bundled data are SYNTHETIC and illustrative, generated from a hyperbola
Q = s / (a + b*s).  Nothing here is a design value, a code value, or a
substitute for a geotechnical engineer working from a real load test.
The factor of safety is a user input (default 2.0), not a code requirement.
"""

import math

# ---------------------------------------------------------------- defaults
DEFAULTS = dict(
    a=0.002,            # mm/kN, hyperbolic intercept (initial flexibility)
    b=1.0 / 3600.0,    # 1/kN, hyperbolic slope -> Chin ultimate 3600 kN
    max_load=3000.0,   # kN, maximum test load in the synthetic curve
    step=250.0,         # kN, load increment
    diameter_mm=600.0,  # pile diameter D
    length_m=18.0,      # pile length L
    e_gpa=25.0,         # concrete elastic modulus E
    design_load=1200.0, # kN, user design (working) load to screen against
    fs=2.0,             # user-chosen factor of safety (NOT a code value)
    noise_pct=3.0,      # % settlement-reading noise for Monte Carlo
    service_mm=12.0,    # user service-settlement limit
    trials=400,
    seed=20270101,
)

SCENARIOS = {
    "full":    dict(a=0.002, truncate=None),
    "stopped": dict(a=0.002, truncate=0.65),   # test stopped at 65% of max
    "soft":    dict(a=0.004, truncate=None),   # soft toe: larger a
    "stiff":   dict(a=0.001, truncate=None),   # stiff response: smaller a
}


# ------------------------------------------------------------------- data
def synthetic_curve(a=DEFAULTS["a"], b=DEFAULTS["b"],
                    max_load=DEFAULTS["max_load"], step=DEFAULTS["step"]):
    """Synthetic load-settlement points [(Q_kN, s_mm), ...].

    Settlement from the hyperbola s = a*Q / (1 - b*Q), rounded to 0.01 mm
    as a dial gauge / LVDT record might be.  SYNTHETIC - not a real test.
    """
    pts = []
    q = 0.0
    while q <= max_load + 1e-9:
        s = a * q / (1.0 - b * q) if q > 0 else 0.0
        pts.append((q, round(s * 100.0) / 100.0))
        q += step
    return pts


def truncate_curve(points, fraction):
    """Points up to `fraction` of the maximum test load (early stop)."""
    q_max = max(q for q, _ in points)
    return [p for p in points if p[0] <= fraction * q_max + 1e-9]


# ------------------------------------------------------------- regression
def linregress(xs, ys):
    """Ordinary least squares -> (slope, intercept, r_squared, sse)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.0, sum((y - my) ** 2 for y in ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    sse = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    sst = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    return slope, intercept, r2, sse


# ---------------------------------------------------------------- methods
def chin_kondner(points):
    """Chin-Kondner: regress s/Q against s; ultimate = 1/slope.

    Returns dict or None if the slope is not positive (no finite ultimate).
    """
    pts = [(q, s) for q, s in points if q > 0 and s > 0]
    if len(pts) < 3:
        return None
    slope, intercept, r2, _ = linregress([s for _, s in pts],
                                         [s / q for q, s in pts])
    if slope <= 0:
        return None
    ultimate = 1.0 / slope
    q_max = max(q for q, _ in points)
    return dict(ultimate=ultimate, slope=slope, intercept=intercept, r2=r2,
                extrapolation=ultimate / q_max, n=len(pts))


def davisson_offset_settlement(q, diameter_mm, length_m, e_gpa):
    """Davisson offset line settlement (mm) at load q (kN).

    s = Q*L/(A*E) + 3.8 mm + D/120   (D in mm; standard textbook form)
    """
    area = math.pi * diameter_mm ** 2 / 4.0          # mm^2
    elastic = q * (length_m * 1000.0) / (area * e_gpa)  # E: GPa = kN/mm^2
    return elastic + 3.8 + diameter_mm / 120.0


def davisson(points, diameter_mm, length_m, e_gpa):
    """Load where the measured curve crosses the Davisson offset line.

    Linear interpolation between the bracketing recorded points.
    Returns None when there is no intersection inside the test range
    (the test did not load far enough for this criterion to trigger).
    """
    diffs = [(q, s - davisson_offset_settlement(q, diameter_mm, length_m, e_gpa))
             for q, s in points]
    for (q1, d1), (q2, d2) in zip(diffs, diffs[1:]):
        if d1 < 0 <= d2:
            return q1 + (q2 - q1) * (0.0 - d1) / (d2 - d1)
    return None


def de_beer(points):
    """De Beer log-log yield: two straight lines in log10(Q)-log10(s).

    Every breakpoint splitting the points into two groups of >= 3 is tried;
    the split minimising total SSE of the two regressions wins, and the
    yield load is the intersection of the two fitted lines.  Returns None
    for degenerate fits or an intersection outside the tested load range.
    """
    pts = [(q, s) for q, s in points if q > 0 and s > 0]
    if len(pts) < 6:
        return None
    xs = [math.log10(q) for q, _ in pts]
    ys = [math.log10(s) for _, s in pts]
    best = None
    for k in range(3, len(pts) - 2):
        m1, c1, _, sse1 = linregress(xs[:k], ys[:k])
        m2, c2, _, sse2 = linregress(xs[k:], ys[k:])
        total = sse1 + sse2
        if best is None or total < best[0]:
            best = (total, k, m1, c1, m2, c2)
    _, k, m1, c1, m2, c2 = best
    if abs(m2 - m1) < 1e-12:
        return None
    x_star = (c1 - c2) / (m2 - m1)
    if x_star < xs[0] or x_star > xs[-1]:
        return None
    return dict(yield_load=10.0 ** x_star,
                yield_settlement=10.0 ** (m1 * x_star + c1),
                breakpoint_load=pts[k][0], slope1=m1, slope2=m2)


def load_at_settlement(points, target_mm):
    """Interpolated load at a settlement, or None if outside the record."""
    pts = sorted(points)
    if target_mm < pts[0][1] or target_mm > pts[-1][1]:
        return None
    for (q1, s1), (q2, s2) in zip(pts, pts[1:]):
        if s1 <= target_mm <= s2:
            if s2 == s1:
                return q1
            return q1 + (q2 - q1) * (target_mm - s1) / (s2 - s1)
    return pts[-1][0]


def load_at_10pct_diameter(points, diameter_mm, chin=None):
    """Load at s = 0.10*D.  Interpolated if reached; otherwise extrapolated
    from the Chin hyperbola and flagged.  Returns (load, extrapolated)."""
    target = 0.10 * diameter_mm
    q = load_at_settlement(points, target)
    if q is not None:
        return q, False
    if chin is None:
        chin = chin_kondner(points)
    if chin is None:
        return None, True
    denom = chin["intercept"] + chin["slope"] * target
    if denom <= 0:
        return None, True
    return target / denom, True


def method_loads(points, diameter_mm, length_m, e_gpa):
    """All four interpretation loads present for this curve (kN)."""
    chin = chin_kondner(points)
    q10, q10_extra = load_at_10pct_diameter(points, diameter_mm, chin)
    db = de_beer(points)
    return dict(
        chin=chin,
        davisson=davisson(points, diameter_mm, length_m, e_gpa),
        de_beer=db["yield_load"] if db else None,
        de_beer_detail=db,
        q10=q10, q10_extrapolated=q10_extra,
    )


def allowable_screen(methods, fs):
    """min(present method loads) / FS.  A screening number only."""
    present = {k: methods[k] for k in ("davisson", "chin_load", "de_beer", "q10")
               if methods.get(k) is not None}
    # chin stored as dict in method_loads; normalise here
    if methods.get("chin") is not None:
        present["chin"] = methods["chin"]["ultimate"]
    present.pop("chin_load", None)
    if not present:
        return None, None
    governing = min(present, key=present.get)
    return present[governing] / fs, governing


# -------------------------------------------------------------- RNG / MC
class Mulberry32:
    """mulberry32 PRNG, identical arithmetic in Python and JavaScript."""

    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def next(self):
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def gauss(self):
        """Standard normal via Box-Muller (consumes two uniforms)."""
        u1 = 1.0 - self.next()
        u2 = self.next()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = p * (len(sorted_vals) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def monte_carlo(points, diameter_mm, length_m, e_gpa, fs, design_load,
                noise_pct, trials=400, seed=DEFAULTS["seed"]):
    """Perturb each settlement reading and re-interpret the whole test.

    Noise sigma = noise_pct% of the reading + 0.1 mm gauge floor.
    Each trial recomputes all four methods; the trial allowable screen is
    min(present methods)/FS (methods absent in that trial are excluded).
    Returns the Chin-ultimate distribution and P(allowable >= design).
    """
    rng = Mulberry32(seed)
    chin_ults, allowables = [], []
    passes = 0
    for _ in range(trials):
        noisy = []
        for q, s in points:
            if q == 0:
                noisy.append((q, s))
            else:
                sigma = noise_pct / 100.0 * s + 0.1
                noisy.append((q, max(0.01, s + rng.gauss() * sigma)))
        m = method_loads(noisy, diameter_mm, length_m, e_gpa)
        allow, _ = allowable_screen(m, fs)
        if m["chin"] is not None:
            chin_ults.append(m["chin"]["ultimate"])
        if allow is not None:
            allowables.append(allow)
            if allow >= design_load:
                passes += 1
    chin_ults.sort()
    allowables.sort()
    n = len(allowables)
    mean = sum(chin_ults) / len(chin_ults) if chin_ults else None
    sd = (math.sqrt(sum((v - mean) ** 2 for v in chin_ults) / len(chin_ults))
          if chin_ults else None)
    return dict(
        trials=trials, valid=n,
        chin_mean=mean, chin_sd=sd,
        chin_p10=percentile(chin_ults, 0.10),
        chin_p50=percentile(chin_ults, 0.50),
        chin_p90=percentile(chin_ults, 0.90),
        allow_p10=percentile(allowables, 0.10),
        allow_p50=percentile(allowables, 0.50),
        allow_p90=percentile(allowables, 0.90),
        p_pass=(passes / n if n else None),
        chin_samples=chin_ults,
    )


# ------------------------------------------------------------ diagnostics
def quality_checks(points, diameter_mm, chin=None):
    """Plain-language data-quality flags (warnings, not code checks)."""
    checks = []
    loads = [q for q, _ in points]
    settles = [s for _, s in points]
    checks.append(("Loads strictly increasing",
                   all(b > a for a, b in zip(loads, loads[1:]))))
    checks.append(("Settlement non-decreasing with load",
                   all(b >= a for a, b in zip(settles, settles[1:]))))
    checks.append(("No duplicate load steps",
                   len(set(loads)) == len(loads)))
    pct_d = 100.0 * max(settles) / diameter_mm
    checks.append((f"Max settlement {max(settles):.2f} mm = {pct_d:.1f}% of D "
                   f"(10%D = {0.10 * diameter_mm:.0f} mm "
                   f"{'reached' if pct_d >= 10 else 'not reached'})", True))
    if chin is not None:
        ratio = chin["extrapolation"]
        checks.append((f"Chin extrapolation ratio {ratio:.2f}x max test load"
                       + (" — above 1.5x, treat ultimate with caution "
                          "(rule-of-thumb warning, not a code limit)"
                          if ratio > 1.5 else " — within 1.5x rule of thumb"),
                       ratio <= 1.5))
    return checks


def early_stop(points, diameter_mm, length_m, e_gpa, fs, design_load,
               noise_pct, trials=400, seed=DEFAULTS["seed"],
               fractions=(0.50, 0.65, 0.80)):
    """Backtest: re-interpret the test as if it had stopped early.

    For each truncation: Chin ultimate + drift vs the full-test value,
    extrapolation ratio, Davisson load (or absent), and the Monte Carlo
    p10-p90 band of the Chin ultimate at that truncation, which shows how
    much less certain the same formula becomes on a shorter test.
    """
    full_chin = chin_kondner(points)
    rows = []
    for frac in fractions:
        sub = truncate_curve(points, frac)
        chin = chin_kondner(sub)
        mc = monte_carlo(sub, diameter_mm, length_m, e_gpa, fs, design_load,
                         noise_pct, trials=trials, seed=seed)
        rows.append(dict(
            fraction=frac, max_load=max(q for q, _ in sub), n=len(sub),
            chin=chin["ultimate"] if chin else None,
            drift_pct=(100.0 * (chin["ultimate"] - full_chin["ultimate"])
                       / full_chin["ultimate"]
                       if chin and full_chin else None),
            extrapolation=chin["extrapolation"] if chin else None,
            davisson=davisson(sub, diameter_mm, length_m, e_gpa),
            chin_p10=mc["chin_p10"], chin_p90=mc["chin_p90"],
        ))
    return rows


def sensitivity(points, p):
    """One-at-a-time sensitivity of Davisson / allowable / P(pass)."""
    variants = [
        ("Diameter D (mm)", "diameter_mm", 0.8, 1.2),
        ("Length L (m)", "length_m", 0.8, 1.2),
        ("Modulus E (GPa)", "e_gpa", 0.8, 1.2),
        ("Factor of safety (user)", "fs", 0.75, 1.25),
        ("Reading noise (%)", "noise_pct", 0.5, 2.0),
    ]
    rows = []
    for label, key, lo_f, hi_f in variants:
        row = dict(label=label, key=key)
        for tag, factor in (("low", lo_f), ("high", hi_f)):
            q = dict(p)
            q[key] = p[key] * factor
            m = method_loads(points, q["diameter_mm"], q["length_m"], q["e_gpa"])
            allow, _ = allowable_screen(m, q["fs"])
            mc = monte_carlo(points, q["diameter_mm"], q["length_m"],
                             q["e_gpa"], q["fs"], q["design_load"],
                             q["noise_pct"], trials=q["trials"], seed=q["seed"])
            row[tag + "_value"] = q[key]
            row[tag + "_davisson"] = m["davisson"]
            row[tag + "_allowable"] = allow
            row[tag + "_p_pass"] = mc["p_pass"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- analyse
def analyse(scenario="full", **overrides):
    p = dict(DEFAULTS)
    p.update(overrides)
    sc = SCENARIOS[scenario]
    points = synthetic_curve(a=sc["a"], b=p["b"],
                             max_load=p["max_load"], step=p["step"])
    if sc["truncate"]:
        points = truncate_curve(points, sc["truncate"])
    m = method_loads(points, p["diameter_mm"], p["length_m"], p["e_gpa"])
    allow, governing = allowable_screen(m, p["fs"])
    mc = monte_carlo(points, p["diameter_mm"], p["length_m"], p["e_gpa"],
                     p["fs"], p["design_load"], p["noise_pct"],
                     trials=p["trials"], seed=p["seed"])
    return dict(
        params=p, scenario=scenario, points=points, methods=m,
        allowable=allow, governing=governing,
        margin=(allow - p["design_load"] if allow is not None else None),
        service_load=load_at_settlement(points, p["service_mm"]),
        mc=mc,
        early=early_stop(points, p["diameter_mm"], p["length_m"], p["e_gpa"],
                         p["fs"], p["design_load"], p["noise_pct"],
                         trials=p["trials"], seed=p["seed"]),
        quality=quality_checks(points, p["diameter_mm"], m["chin"]),
        sensitivity=sensitivity(points, p),
    )


def _fmt(v, unit="kN"):
    return "not reached in test range" if v is None else f"{v:,.0f} {unit}"


def main():
    r = analyse()
    p, m, mc = r["params"], r["methods"], r["mc"]
    print("BD Pile Load Test Interpreter — SYNTHETIC illustrative curve")
    print(f"Pile D={p['diameter_mm']:.0f} mm, L={p['length_m']:.0f} m, "
          f"E={p['e_gpa']:.0f} GPa; test 0-{p['max_load']:.0f} kN, "
          f"max settlement {r['points'][-1][1]:.2f} mm")
    print("\nInterpretation of the same curve:")
    print(f"  Davisson offset limit : {_fmt(m['davisson'])}")
    print(f"  Chin-Kondner ultimate : {_fmt(m['chin']['ultimate'])} "
          f"(R2={m['chin']['r2']:.4f}, extrapolation "
          f"{m['chin']['extrapolation']:.2f}x max test load)")
    print(f"  De Beer log-log yield : {_fmt(m['de_beer'])}")
    print(f"  Load at 10%D          : {_fmt(m['q10'])}"
          + (" (extrapolated via Chin fit)" if m["q10_extrapolated"] else ""))
    print(f"  Load at {p['service_mm']:.0f} mm service settlement: "
          f"{_fmt(r['service_load'])}")
    print(f"\nAllowable screen = min(methods)/FS({p['fs']:.1f}, user choice) "
          f"= {_fmt(r['allowable'])} (governed by {r['governing']})")
    print(f"Design load {p['design_load']:,.0f} kN -> margin "
          f"{r['margin']:+,.0f} kN (screening only, not a safety verdict)")
    print(f"\nMonte Carlo ({mc['trials']} trials, {p['noise_pct']:.0f}% reading "
          f"noise + 0.1 mm floor): Chin ultimate mean {_fmt(mc['chin_mean'])}, "
          f"p10-p90 {_fmt(mc['chin_p10'])} to {_fmt(mc['chin_p90'])}; "
          f"P(allowable screen >= design) = {100 * mc['p_pass']:.1f}%")
    print("\nEarly-stop backtest (same test, stopped sooner):")
    for row in r["early"]:
        print(f"  stop {100 * row['fraction']:.0f}% (max {row['max_load']:.0f} kN): "
              f"Chin {_fmt(row['chin'])} (drift {row['drift_pct']:+.1f}%, "
              f"extrapolation {row['extrapolation']:.2f}x, MC p10-p90 "
              f"{row['chin_p10']:,.0f}-{row['chin_p90']:,.0f} kN), "
              f"Davisson {_fmt(row['davisson'])}")
    print("\nData-quality checks:")
    for text, ok in r["quality"]:
        print(f"  [{'ok' if ok else 'warn'}] {text}")
    print("\nScreening/teaching tool on synthetic data — not pile design.")


if __name__ == "__main__":
    main()
