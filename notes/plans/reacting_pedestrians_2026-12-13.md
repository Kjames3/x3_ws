# CBF, give-way cone row and ORCA against pedestrians who react

Written 2026-12-13 about 03:10, **before the harness existed or any run**. Do not
edit the rules after seeing results; add results and deviations below them.
Offline only. Nothing here changes `cbf_filter.py`, `server_x3.py` or the robot.

## Harness

`src/tools/nav/scenario_sim.py`. Point-mass robot with the Design_v2 footprint,
command delay 0.3 s, acceleration 1.0 m/s^2, cruise 0.26 m/s (`vx_max`), heading
fixed, goal ahead (or parked). Live CBF settings: footprint
0.32/0.32/0.293/0.293, margin 0.05, gamma 1, person radius 0.25, person gamma 1,
lidar gate 0.12-1.0 m with a point for the person's legs, people speed cap.

Pedestrians follow a social-force model (generic textbook values, not fitted to
our walkers) with a short look-ahead. Reaction to the robot: `blind` (none),
`partial`, `full`, and `mixed` (per person 20% blind, 40% partial, 40% full).
Desired speed 0.8-1.6 m/s.

Tracker error: heading error heavy-tailed (median about 7 deg, 90th percentile
about 25 deg), speed 8%, position 5 cm, 0.2 s latency, 0.5 s before a new person
counts.

## Controllers

| name | person rows | who counts as moving |
|---|---|---|
| `goal` | none (drives at the goal) | reference only |
| `today` | radial CBF | front camera (+/-48 deg), forward distance <= 1.8 m |
| `radial360` | radial CBF | all round, <= 3.5 m |
| `cone360` | cone row from `t3/cbf-give-way`, +10 deg | all round, <= 3.5 m |
| `orca360` | ORCA, full share, disc round the v2 outline | all round, <= 3.5 m |

All but `goal` get the same lidar points, noise, delay and speed cap.
`radial360` separates "sees people earlier" from "better constraint".

## Scenarios

Head-on, crossing at 90 and 45 deg, overtaking from behind, standing person in
the path, and passers (head-on line 0.7-1.2 m to the side). Head-on, overtaking
and standing on an open floor and in 2.2 m and 1.6 m corridors; passers open and
2.2 m; crossings open. Robot driving to a goal, and parked for head-on and
crossings. Speed, offset and timing random. Seeds 0-49 are for building the
harness; **results use seeds 1000-1199** and are run once.

## Validity gates (checked before reading results)

1. With reaction off, no tracker error or latency and `give_way_sim`'s settings,
   the harness gives its parked head-on contact result for today's CBF and for
   the cone row (within 10 points). This is a test.
2. A `full` walker against a parked robot with no controller touches it in at
   most 5% of head-on episodes. Otherwise the reaction model is not believable.
3. With no person, the robot reaches the goal.

## Measures

Touch = the person disc (r 0.25) reaches the robot outline. Also: centre distance
< 0.55 m (legacy), goal reached and time, wall touches, freezing, needless moves
(passers: the robot leaves its no-person path by more than 0.15 m), and
**pedestrian burden** (extra path walked and time lost compared with no robot).

## Pass rule: is a controller worth a robot trial?

Against `today`, on held-out seeds, robot driving to a goal, pooled over the
approach scenarios (head-on, both crossings, overtaking, standing) and their
floors. All must hold:

1. Touch rate lower by at least 10 points with `blind` walkers **and** with
   `full` walkers.
2. Needless moves for passers at most 15 points higher.
3. With `full` walkers, mean extra path per person at most 0.10 m higher.
4. Goal reached at most 5 points less often; wall touches at most 2 points more.
5. No single scenario-and-floor cell more than 10 points worse on touches.

The ranking between controllers is called robust only if it is the same for all
four reaction settings.

## What this cannot show

Real touch rates, or how people treat this robot. It ranks controllers under an
assumed pedestrian model and finds failure cases to test for real.

## Changes to the pedestrian model before any controller result was read

- Gate 2 failed with the first values (full walkers touched a parked robot in 13%
  of head-on episodes, seeds 0-99). The look-ahead was raised from 1.5 s to 3.0 s,
  chosen on design seeds 0-49.
- After the first design-seed run (seeds 0-49, about 03:15): the lidar leg point
  was at the person's centre while touch is counted 0.25 m from it, so every
  standing person counted as touched. The point now sits on the 0.25 m cylinder's
  near surface. The centre version and 0.15 m are run as sensitivity checks,
  along with a 0.1 s command delay and a perfect tracker.

## Results (2026-12-13, seeds 1000-1199, run once; rules above unchanged)

Run report `artifacts/runs/2026-12-13_034553_scenario_sim/`: tables, per-episode
CSV, plot, clip (also `renders/09_reacting_pedestrians_cbf_cone_orca.mp4`; its
cases were picked to show failures).

**No controller is worth a robot trial under the rule.** Change against `today`:

| rule | radial360 | cone360 | orca360 |
|---|---|---|---|
| 1. touches, blind walkers (needs -10 pts) | -0.9 | -11.8 pass | -4.6 |
| 1. touches, full walkers (needs -10 pts) | -0.5 | -5.9 | -3.3 |
| 2. needless moves for passers (max +15) | +55.1 | +47.1 | +14.1 pass |
| 3. extra path per walker | pass | pass | pass |
| 4. goal and wall touches | pass | pass | pass |
| 5. worst cell (max +10) | +0.5 pass | +25.0 | +1.5 pass |

Fewest touches first, the same for all four reaction settings, so the ranking is
robust by the rule's definition: cone360, orca360, radial360, today.

Touch rate by walker reaction (approach scenarios, goal-driven, %):

| walkers | no controller | today | radial360 | cone360 | orca360 |
|---|---|---|---|---|---|
| blind | 100 | 73 | 72 | 61 | 68 |
| partial | 56 | 53 | 44 | 33 | 40 |
| full | 12.6 | 11.1 | 10.6 | 5.3 | 7.8 |

The blind gap between no controller and today is the standing person, whom the
CBF stops short of. Against walking people `today` is close to no person
handling.

Not part of the rule:

- `radial360` changes who is moving at the touch more than how often it happens:
  with full walkers the robot was driving toward the person in 49% of `today`'s
  touches and 2% of `radial360`'s.
- `cone360` halves the time walkers lose (0.84 s against 1.79 s, full). The
  burden rule (extra path) does not separate the controllers.
- Rule 1 for full walkers left little room: `today` is at 11.1%, so passing
  needed 1.1% or lower.
- `cone360`'s worst cell is overtaking in a 2.2 m corridor (26% against 1%): in
  all 52 touches robot and walker had moved to the same side. In `ConeFilter`
  the "closing" test uses the walker's own velocity, so an overtaker from behind
  passes it, and the side is then chosen from their current offset only. Design
  lead: gate on relative velocity, or only on people approaching from ahead. Not
  changed or rerun.
- Goal reaching and freezing with blind walkers: the CBF controllers have no
  planner and wait behind a standing person; ORCA steers round. On the robot Nav2
  would replan, so ORCA's higher goal rate is not a fair gain.

Variations (`sensitivity.md`): no verdict changes. A perfect tracker (no latency,
no 0.5 s confirmation and no noise, all at once) has the largest effect: ORCA
goes from -4.6 to -34.6 on blind touches and from +14 to -21 on needless moves.
The two leg-point variations are distorted by the standing artifact; see the note
in `sensitivity.md`.

`today` was modelled as front camera only. That matches the 12-03 and 12-04 runs
(`cbf_feed.txt` = default, `X3_LIDAR_PERSONS_CBF` unset).

Limits: one person at a time; an assumed pedestrian model (`partial` walkers still
hit a parked robot 68-87% of the time, so that setting is close to blind); no
person memory, no ToF, no path planner; heading fixed; point-mass robot.

After the run, `scenario_sim.py` was changed to load a private copy of
`orca_cbf_compare` (its constant overrides were leaking into that module's test).
The held-out grid was rerun: all 68,000 episodes match the saved ones.
