# Browser work reduction — 2026-11-09

Frontend-only change deployed, scene-view v29; higher detail and 2.5 cm points
preserved. No server restart, geometry sampling or bandwidth change.

OAK world points now upload only on new clouds. A single object matrix maps
odom coordinates into the current robot-relative scene; pose-only changes no
longer retransform/reupload every point. This removes work when pose changes
independently of clouds; in OAK-only view these streams often arrive together,
so savings may be small. Matrix auto-update disabled, world update explicitly
marked. Spatial splat sizing still uses original world-space distances.
Repeated single-line status/hint/chip assignments now skip unchanged strings,
reducing unnecessary DOM invalidation. Not all UI writes are covered.

Tests: renderer matrix arguments match prior per-point equations for 45 translated/
rotated point/pose cases. Existing splat spacing tests, syntax and diff checks pass.
Live point view showed ~6412 points with no render error; splat regression checked.
Backup on robot: artifacts/oak-pacing-2026-11-09/pre-change/.

Timing evidence is LIMITED. Initial baseline was preview-throttled (~1 FPS,
~1006 ms intervals) and INVALID. Updated active short sample: 59.95 FPS,
p95 24.3 ms, 6412 points. Subsequently the old renderer in a separate temporary
baseline page: 58.00 FPS, p95 24.3 ms, 6297 points. Each sampled ~8 s after
2 s warmup. These samples do NOT establish a substantial improvement or that
the previous 40 FPS issue is fixed. Earlier preview activation affected rendering;
viewport later changed from 1280x800 to 539x1360 without a fixed viewport lock.
Do not compare these with prior-turn FPS as a controlled performance experiment.

Temporary baseline files removed and test tab closed. Evidence saved in
artifacts/oak-pacing-2026-11-09/browser-check.json. No reliable FPS gain claimed.
Next if uneven pacing persists: controlled fixed-viewport user-browser trace
including rendering/layout/GPU timing, with constant camera/video/view settings,
before further visual compromises. Density and point size stay as requested.
