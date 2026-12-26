# Map-aware avoidance against today's CBF, cone row and ORCA

Written 2026-12-25 before the planner was run. Offline only; nothing on the robot changes.
Same simulator, walkers, noise and pass rule as `reacting_pedestrians_2026-12-13.md`.

**Idea.** Instead of a push straight away from the person, try several hundred short manoeuvres (direction,
speed, how long, then stop or go on to the goal). Roll each 4 s ahead against the walls known from the map and
lidar, and against several guesses of the person's path. Take the cheapest. The CBF stays behind it for walls
and anything close.

**Arms.** `aware35` (people seen within 3.5 m, as the 12-13 arms) and `aware60` (6 m). `cone60` and `orca60`
get the same 6 m, to separate seeing farther from planning better. `today`, `cone360`, `orca360` as before.

**Rule.** The five-part rule of 12-13, unchanged. Tuning on seeds 0-49 only. Result on seeds 3000-3199, run once.

**Cannot show.** Real touch rates: one person, straight walls, an assumed pedestrian, fixed heading. The 6 m
range assumes the lidar tracker gives the same quality at 6 m as at 3.5 m, which is not measured here.

**Frozen before the result run** (17 variants tried on seeds 0-19): direction guesses +-2.5 and 6 deg, wanted gap
0.12 m, person velocity averaged over 0.8 s. On the practice seeds this moved for about 46% of passers, so
rule 2 (+15 points) was already expected to fail. The `mixed` walkers are left out to save time; the rule does not use them.

## Results (seeds 3000-3199, run once, 71,400 episodes)

Touches (%), robot driving to a goal, approach scenarios:

| walkers | today | cone360 | orca360 | cone60 | orca60 | aware35 | aware60 |
|---|---|---|---|---|---|---|---|
| blind | 72.5 | 60.8 | 68.4 | 56.7 | 67.2 | 50.5 | 38.6 |
| partial | 54.4 | 32.5 | 40.9 | 30.0 | 40.1 | 22.9 | 14.9 |
| full | 11.5 | 5.5 | 7.5 | 4.7 | 7.5 | 4.3 | 2.4 |
| passers: robot moved | 3.8 | 48.1 | 14.6 | 58.3 | 16.2 | 20.2 | 48.8 |
| passers: touched | 0.9 | 5.8 | 0.9 | 5.8 | 1.1 | 2.5 | 6.5 |

**No arm passes the rule.** `aware35` misses it narrowly: needless moves +16.4 (limit +15) and full walkers -7.2
(needs -10; today is at 11.5, so there is little to win). `aware60` has the fewest touches in every reaction
setting but moves for half the passers and touches 6.5% of them against 0.9% today: stepping aside too early,
on an uncertain direction, sometimes steps into them. Seeing 6 m helps the planner far more than cone or ORCA.
Corridors of 1.6 m stay hard (40% with partial walkers).

Not a like-for-like gain: only the `aware` arms use the walls beyond 1 m. Planning takes about 3 ms in numpy on the laptop.
Next: act later when the direction is uncertain, then check on new seeds and on the recorded walkers.
