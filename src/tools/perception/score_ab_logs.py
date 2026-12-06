#!/usr/bin/env python3
"""Score ab_comparison_test.py CSV logs against a tape-measured ground truth.

The A/B logger records `max_obs_speed` at 10 Hz but has no ground truth, so a
run on its own only says "the estimator reported something". Give it the true
walking speed (measured with a tape and a stopwatch) and it becomes a real
accuracy number.

Usage
  # phantom-velocity check: robot parked, nobody moving
  python3 score_ab_logs.py logs/ab_predictive_*.csv --static

  # accuracy check: person walked a measured line at a known speed
  python3 score_ab_logs.py logs/ab_predictive_*.csv --true-speed 1.35

  # compare two models (same protocol, one run each)
  python3 score_ab_logs.py logs/ab_v3.csv logs/ab_c25.csv --true-speed 2.1
"""

import sys as _sys
from pathlib import Path as _Path
_SRC_DIR = str(_Path(__file__).resolve().parents[2])  # runtime modules (drivers_x3, velocity_estimator, ...) live in src/
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

import argparse
import csv
import statistics as st
from pathlib import Path


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def stats(path, true_speed, static, gate):
    """The numbers summarize() prints, as one table row."""
    rows = load(path)
    row = dict(log=Path(path).name, rows=len(rows), seconds=len(rows) / 10, mode='static' if static else 'walk')
    if not rows:
        return row
    spd = [float(r["max_obs_speed"]) for r in rows]
    seen = [(float(r["max_obs_speed"]), float(r["min_obstacle_dist"])) for r in rows
            if int(r["n_obstacles"]) and float(r["min_obstacle_dist"]) <= gate]
    row.update(seen_frames=len(seen), seen_pct=100 * len(seen) / len(rows))
    if static:
        row.update(phantom_mean=st.mean(spd), phantom_p95=sorted(spd)[int(.95 * len(spd))],
                   phantom_max=max(spd), frames_over_0p30=sum(s > 0.30 for s in spd))
    elif seen:
        s_ = sorted(x[0] for x in seen)
        peak = s_[int(0.95 * (len(s_) - 1))]
        row.update(median=st.median(s_), p95=peak, max=max(s_), closest_m=min(x[1] for x in seen))
        if true_speed:
            row.update(true_speed=true_speed, p95_error=peak - true_speed,
                       p95_error_pct=100 * (peak - true_speed) / true_speed)
    return row


def summarize(path, true_speed, static, gate):
    rows = load(path)
    if not rows:
        return f"{Path(path).name}: empty"
    spd = [float(r["max_obs_speed"]) for r in rows]
    dist = [float(r["min_obstacle_dist"]) for r in rows]
    nobs = [int(r["n_obstacles"]) for r in rows]
    # Only rows where a pedestrian was actually inside the useful depth window.
    seen = [(s, d) for s, d, n in zip(spd, dist, nobs) if n and d <= gate]

    out = [f"\n{Path(path).name}   {len(rows)} rows @10Hz = {len(rows)/10:.1f}s"]
    out.append(f"  frames with a tracked obstacle <= {gate:.1f} m : {len(seen)}"
               f" ({100*len(seen)/len(rows):.0f}%)")

    if static:
        # Nothing is moving, so every non-zero reading is a phantom.
        out.append(f"  PHANTOM: mean {st.mean(spd):.3f}  p95 {sorted(spd)[int(.95*len(spd))]:.3f}"
                   f"  max {max(spd):.3f} m/s   (all of this should be ~0)")
        out.append(f"  frames reporting > 0.30 m/s : "
                   f"{sum(s > 0.30 for s in spd)} / {len(spd)}")
        return "\n".join(out)

    if not seen:
        out.append("  no in-range detections -- walk closer than the gate or check the estimator")
        return "\n".join(out)

    s = sorted(x[0] for x in seen)
    peak = s[int(0.95 * (len(s) - 1))]      # p95, not max: max is a single-frame spike
    med = st.median(s)
    out.append(f"  reported speed  median {med:.2f}  p95 {peak:.2f}  max {max(s):.2f} m/s")
    out.append(f"  closest approach {min(x[1] for x in seen):.2f} m")
    if true_speed:
        out.append(f"  TRUE {true_speed:.2f} m/s -> p95 error "
                   f"{peak - true_speed:+.2f} m/s ({100*(peak-true_speed)/true_speed:+.0f}%)")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="ab_*.csv logs to score")
    ap.add_argument("--true-speed", type=float, default=None,
                    help="tape-measured walking speed for the run, m/s "
                         "(distance between the marks / stopwatch time)")
    ap.add_argument("--static", action="store_true",
                    help="nothing was moving: score every reading as a phantom")
    ap.add_argument("--gate", type=float, default=1.8,
                    help="only count detections inside this range, m (default 1.8, "
                         "the deploy gate)")
    ap.add_argument("--no-report", action="store_true", help="skip the timestamped tables/plot")
    a = ap.parse_args()
    for p in a.csv:
        print(summarize(p, a.true_speed, a.static, a.gate))
    print()
    if not a.no_report:
        write_report(a)


def write_report(a):
    """artifacts/runs/<time>_score_ab_logs: per-log table and a speed-over-time plot."""
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "common"))
    import run_report as rr
    rep = rr.RunReport("score_ab_logs", dataset=_Path(a.csv[0]).parent)
    rep.write_table("logs", [stats(p, a.true_speed, a.static, a.gate) for p in a.csv])

    def draw(ax):
        for p in a.csv:
            rows = load(p)
            ax.plot([i / 10 for i in range(len(rows))], [float(r["max_obs_speed"]) for r in rows],
                    lw=1, label=_Path(p).stem)
        if a.true_speed:
            ax.axhline(a.true_speed, color="k", ls="--", lw=1, label="true speed")
        ax.axhline(0.30, color="r", ls=":", lw=1, label="0.30 m/s")
        ax.set_xlabel("time (s)"); ax.set_ylabel("max_obs_speed (m/s)"); ax.legend(fontsize=7)
        ax.set_title("Reported speed over time" + (" (static: all motion is phantom)" if a.static else ""))
    rep.save_plot("speed_over_time", draw)
    print(f"report: {rep.finish()}")


if __name__ == "__main__":
    main()
