Head-on: virtual robot on the walker's path or 0.3 m beside it, nothing asked of it.
contact = centre distance < 0.55 m; overlap = person disc touches the outline; moved = travelled > 0.1 m;
side / back = median travel across / along their line.

| split | policy | n | contact % | overlap % | median gap m | side m | back m |
|---|---|---|---|---|---|---|---|
| p01 (pick) | today (radial row, 1.8 m) | 537 |  91 |  96 | 0.31 | 0.04 | 0.71 |
| p01 (pick) | cone, 3.5 m | 537 |  54 |  62 | 0.52 | 0.39 | 0.10 |
| p01 (pick) | cone +10 deg, 3.5 m | 537 |  38 |  45 | 0.66 | 0.56 | 0.13 |
| p01 (pick) | cone +20 deg, 3.5 m | 537 |  29 |  32 | 0.80 | 0.68 | 0.14 |
| p02 (check) | today (radial row, 1.8 m) | 780 |  92 |  94 | 0.30 | 0.05 | 0.65 |
| p02 (check) | cone, 3.5 m | 780 |  59 |  68 | 0.47 | 0.38 | 0.09 |
| p02 (check) | cone +10 deg, 3.5 m | 780 |  46 |  52 | 0.59 | 0.52 | 0.13 |
| p02 (check) | cone +20 deg, 3.5 m | 780 |  35 |  41 | 0.74 | 0.64 | 0.14 |
| free runs, both walkers | today (radial row, 1.8 m) | 543 |  87 |  94 | 0.35 | 0.07 | 0.79 |
| free runs, both walkers | cone, 3.5 m | 543 |  44 |  55 | 0.59 | 0.44 | 0.11 |
| free runs, both walkers | cone +10 deg, 3.5 m | 543 |  32 |  37 | 0.71 | 0.58 | 0.16 |
| free runs, both walkers | cone +20 deg, 3.5 m | 543 |  21 |  26 | 0.87 | 0.75 | 0.23 |
| all | today (radial row, 1.8 m) | 1860 |  90 |  95 | 0.31 | 0.05 | 0.71 |
| all | cone, 3.5 m | 1860 |  53 |  63 | 0.52 | 0.40 | 0.10 |
| all | cone +10 deg, 3.5 m | 1860 |  39 |  46 | 0.66 | 0.55 | 0.14 |
| all | cone +20 deg, 3.5 m | 1860 |  29 |  34 | 0.79 | 0.68 | 0.16 |

Head-on, all episodes, by how the walker actually walked (straight = within 0.3 m of a line from 3 m out).
| policy | straight n | straight contact % | curved n | curved contact % |
|---|---|---|---|---|
| today (radial row, 1.8 m) | 990 |  92 | 870 |  88 |
| cone, 3.5 m | 990 |  42 | 870 |  66 |
| cone +10 deg, 3.5 m | 990 |  29 | 870 |  52 |
| cone +20 deg, 3.5 m | 990 |  24 | 870 |  35 |

Person passes 1.2 m to either side: the robot should stay put.
| split | policy | n | moved % | contact % | overlap % |
|---|---|---|---|---|---|
| p01 (pick) | today (radial row, 1.8 m) | 358 |   5 |   2 |   3 |
| p01 (pick) | cone, 3.5 m | 358 |  32 |   5 |   8 |
| p01 (pick) | cone +10 deg, 3.5 m | 358 |  41 |   3 |   5 |
| p01 (pick) | cone +20 deg, 3.5 m | 358 |  69 |   3 |   4 |
| p02 (check) | today (radial row, 1.8 m) | 520 |  10 |   5 |   6 |
| p02 (check) | cone, 3.5 m | 520 |  40 |   8 |  11 |
| p02 (check) | cone +10 deg, 3.5 m | 520 |  51 |   7 |   8 |
| p02 (check) | cone +20 deg, 3.5 m | 520 |  69 |   6 |   7 |
| free runs, both walkers | today (radial row, 1.8 m) | 362 |  12 |   6 |   7 |
| free runs, both walkers | cone, 3.5 m | 362 |  41 |   8 |  11 |
| free runs, both walkers | cone +10 deg, 3.5 m | 362 |  54 |   6 |   8 |
| free runs, both walkers | cone +20 deg, 3.5 m | 362 |  78 |   5 |   6 |
| all | today (radial row, 1.8 m) | 1240 |   9 |   4 |   6 |
| all | cone, 3.5 m | 1240 |  38 |   7 |  10 |
| all | cone +10 deg, 3.5 m | 1240 |  49 |   6 |   7 |
| all | cone +20 deg, 3.5 m | 1240 |  72 |   5 |   5 |

Tracker velocity heading error vs the next 0.5 s of walking, by distance to the point they walk through.
| split | distance m | n | median deg | 90th deg |
|---|---|---|---|---|
| p01 (pick) | 0.0-1.8 | 4491 | 6 | 20 |
| p01 (pick) | 1.8-3.0 | 2318 | 7 | 21 |
| p01 (pick) | 3.0-4.5 | 1090 | 8 | 24 |
| p02 (check) | 0.0-1.8 | 7059 | 7 | 26 |
| p02 (check) | 1.8-3.0 | 4077 | 8 | 26 |
| p02 (check) | 3.0-4.5 | 1764 | 8 | 29 |
| free runs, both walkers | 0.0-1.8 | 5884 | 7 | 24 |
| free runs, both walkers | 1.8-3.0 | 3564 | 7 | 25 |
| free runs, both walkers | 3.0-4.5 | 1420 | 6 | 24 |
| all | 0.0-1.8 | 17434 | 7 | 23 |
| all | 1.8-3.0 | 9959 | 7 | 24 |
| all | 3.0-4.5 | 4274 | 7 | 26 |
