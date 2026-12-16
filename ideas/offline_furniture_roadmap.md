# Offline furniture and Reality view roadmap

Updated 2026-12-15. Steps 1 and 3-6 are done. **Step 2** is what remains, and it
needs a drive around the furniture sides not yet viewed.
Baseline commit `870fe67` includes bounded persistence and foreground occlusion
handling. Both have passed offline replay. Deployment and live validation are pending.
See [PROGRESS.md](../PROGRESS.md) for implementation history.

## Work in order

1. [x] **Detect landmark changes.** Start with a read-only report for each saved
   furniture ID across both lab drives. Distinguish confirmed, insufficiently
   observed, likely absent and possibly moved. Include supporting frames, dates
   or timestamps, viewing angles and confidence. Follow the C3 checks below.
2. [ ] **Refine the map across recordings.** Register well-aligned scans in the
   survey frame. Use repeated observations of stationary furniture to refine
   position, yaw and dimensions. Compare against a held-out drive. Keep adjacent
   tables separate and exclude suspected moves from the fit.
   `scripts/landmark_refine.cjs` fits position and yaw to edges seen from outside
   in both drives (one proposal so far, T8). Most landmarks need a drive that goes
   around the sides not yet viewed. Dimensions and yaw are still open.
3. [x] **Improve furniture geometry.** Use measured tops, seats and backrests
   to replace generic white models. Add legs where supported. Inspect T10, C1
   and the tall T12 table against the point cloud from several angles.
   `scripts/landmark_geometry.cjs` writes a copy of the survey with measured
   parts, which the Reality view draws. Armrests are not modeled yet.
4. [x] **Build an offline Reality replay viewer.** Reuse the GUI renderer with
   pause, seek, layer toggles and before/after comparison. Rebuild tracker history
   after seeking. Show scan timestamps and reception gaps separately.
   Run `node scripts/reality_replay.cjs` and open `http://127.0.0.1:8137`.
5. [x] **Polish the view.** Compare lighting, material contrast, shadows and
   transparency on identical frames. Keep live returns visible and measure
   frame time before selecting defaults.
   Selected thinner wall glass. Shadow maps, darker
   furniture, stronger directional light and longer fog were not adopted.
6. [x] **Persist reviewed changes.** Preview additions, removals and moves.
   Save approved changes as a versioned survey with stable IDs, evidence and
   rollback. Preserve the original master scan.
   Run `node scripts/reality_replay.cjs` and open `http://127.0.0.1:8137/review`.

## First experiment

Inspect [survey-live.js](../src/web/survey-live.js) for association and visibility
logic and [survey_objects.cjs](../scripts/survey_objects.cjs) for existing change
analysis. Count independent viewpoints with clear lines of sight. Treat blocked
views, poor alignment, stale data and missing scans as unknown. A held model
is not a new observation. Require matching evidence at a destination before
calling an object moved.

* **Lab C3** was never confirmed. The estimated robot center entered the saved
  footprint in 8 earlier and 4 later samples. From 1–3 m away, 217 earlier and
  454 later samples contained zero returns within 20 cm of its center at
  0.35–1.05 m height. Check the whole oriented footprint and rays continuing
  beyond it. A moved chair and an incorrect original fit are both plausible.
* **Lab controls** include intermittent T10 and C1 and scan-supported T12.
  Verify that temporary gaps do not trigger removals.
* **Apartment controls** include a moved chair, wagon and whiteboard. A2 and
  B2 are the wagon. B3 is part of the leaning whiteboard. Check that removal
  of the old wagon preserves nearby whiteboard points. Review ambiguous matches.

## Replay inputs and baseline

Raw recordings and derived files are local under `artifacts/master_lab/` and
are excluded from Git. A fresh checkout needs a copy for recorded replay.
Use `manual01_map/surroundings.survey.json`, each listed drive's `.ndjson`
and matching `-furniture.json`. Apartment data is in `apartment_ref/`,
`apartment_changes/` and their corresponding `_map/` directories.

Run from the repository root in PowerShell. The first check works without recordings.

```powershell
node tests/web/survey_association_check.cjs
$root = "artifacts/master_lab"
foreach ($drive in "1797374819767", "1797378004002") {
    node tests/web/survey_association_check.cjs "$root/manual01_map/surroundings.survey.json" "$root/drive-$drive.ndjson"
}
```

| Drive | Samples | Short gaps | Missing samples | Close pairs |
| --- | ---: | ---: | ---: | ---: |
| 1797374819767 | 1,239 | 14 → 3 | 129 → 70 | 0 |
| 1797378004002 | 1,442 | 30 → 13 | 332 → 217 | 0 |

Arrows compare `324c0d3` with `870fe67`. Short gaps count interruptions
between sightings up to 5 seconds apart. Missing samples count absent
landmark observations between sightings up to 10 seconds apart. Close pairs
are same-kind centers under 30 cm apart. Also check unique IDs per frame.
These metrics measure replay behavior. Verify visual jitter in the renderer.

After each feature or fix, record results in PROGRESS.md and commit to main.
