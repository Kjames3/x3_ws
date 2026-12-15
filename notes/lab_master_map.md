# Lab survey, 14 December 2026

## Persistent furniture landmarks

Run the furniture review first, followed by the single-survey exporter.
For the recorded lab drive the commands are

```powershell
node scripts/lab_furniture.cjs artifacts/master_lab/manual01_map artifacts/master_lab/drive-1797374819767.ndjson
node scripts/lab_surroundings.cjs artifacts/master_lab/manual01
```

Keep `furniture-landmarks.json` alongside the master and review. It stores
survey-scoped IDs, positions and dimensions in metres, yaw in radians and
replay match counts. The source label is for display and may change on a
rebuild. Within one master a unique same-class fit within 12 cm horizontally
and 8 cm in surface height retains its ID. Ambiguous matches stop the build.
Changing the master requires a separate registry. After editing the review,
rerun both commands. Without replay, unchanged fits retain their prior counts.
The deferred list keeps uncertain and excluded items separate from models.

Load the rebuilt `surroundings.survey.json` in the updated GUI and align
to LiDAR. In Reality view, **Saved furniture outlines** shows teal outlines
for previously matched fits and amber for survey-only fits. The Highlight
menu identifies each by its review label. The outlines remain visible
during a missing object detection while alignment is valid. They show
historical geometry and cannot establish that a path is clear. The live
tracker still controls which solid models appear. This display layer does
not publish robot landmarks or affect navigation. Cross-pass exports keep
their original behavior because they can contain a different map frame.

### Live association

With the landmark survey aligned and matching enabled, the display pairs
tracks by kind, observed level, distance and orientation. It favors recent
matches and allows one assignment per track and landmark. Strongly overlapping
same-kind fits at similar heights compete for one displayed model. A broad
spread of LiDAR returns across a known surface can also confirm it over
multiple scans. Chairs additionally require upright backrest evidence.
This lets an elevated tabletop appear outside the ordinary desk height band.
The display can hold a model for 1.25 seconds after evidence drops. Held and
scan-only fits never suppress live voxels. The static survey outlines reflect
the saved review, independent of current tracking.

Run `node tests/web/survey_association_check.cjs` for synthetic cases. Append
the single-survey JSON path and the drive NDJSON path for a comparison with
the matching tracker replay. Track, scan and held counts are model samples.
A start means a model became visible after being absent. These counts do
not measure recognition accuracy.

## Full-resolution furniture review

From the workspace root, run

```powershell
node scripts/lab_furniture.cjs artifacts/master_lab/manual01_map
node tests/web/lab_furniture_check.cjs
```

The input is the original binary XYZ `lab.ply` and its `summary.json`.
The extractor reads the 2 cm master directly and examines heights 4–125 cm.
In 6 cm horizontal cells it groups returns in separate height layers, then
fits oriented rectangles to connected patches. The seat or table level may
be an underside. A chair also requires a broad vertical strip near an edge.
Vertical support evidence can include nearby panels, casters or clutter.
Screening thresholds assume the sampling density of this master.

Open `furniture.html` beside the master. Select an ID on the plan to locate
its review card. Drag a cloud to rotate it or
double-click to enlarge. The companion `furniture.json` stores measured
spans and local support positions in metres, with yaw in radians. Local
positive Y faces the backrest. IDs apply only to this extraction. An empty
`issues` list means the geometry passed screening. No result is automatically
published to the GUI, robot or landmark store.

Desk splits require a seam or a change in occupied width. A continuous
side panel counts once. Radial arms require low returns near the ends and
a compact central post. These are estimates of base geometry, not wheel
measurements. For partially hidden seats, the extractor checks for an
overlapping desk before excluding its height band. Check the chair back
and base visually where desk supports could be confused with chair legs.
Stacked decks and enclosed sides flag possible storage for review.
Screening checks geometry only. IDs can change when the fits change.

To retain reviewed identities locally, place `furniture-review.json` beside
the master. Set `survey` to the SHA-256 digest of `lab.ply` and supply an
`entries` array. Each entry has the source `id`, a unique lowercase slug
`key`, `kind`, `note`, `status`, and the original patch's `x`, `y`, `z`
(seat or surface level) and `samples`. The extractor checks the digest
and matches by geometry so renumbering cannot transfer a correction.
Use `group` with a physical `count` for a shared outline, `partial` for an
uncertain fit, `fragment` for part of a larger object and `exclude` for
non-furniture. Only use `verified` with a confirmed individual fit.
Changing class clears the old inferred height and supports. Review data
and the generated report stay local. The source cloud remains unchanged.

To compare both extractions against saved tracker output, append the drive
path as a second argument, for example
`artifacts/master_lab/drive-1797374819767.ndjson`. This requires a matching
`drive-1797374819767-furniture.json` replay with frame index, live objects and
matched objects, plus the original `surroundings.survey.json` in the map folder.
Counts include repeated observations. Comparison uses the same saved live
tracks for both versions. A null seat field falls back to object height.
Run without a drive to rebuild the geometry review without match counts.

Open `artifacts/master_lab/manual01_map/display/viewer.html` locally in a WebGL browser.
The white marker follows the retained robot poses. The environment is static.
Use Overhead for the floor plan, or lower Cut height to see through tall walls.
The viewer bundles Three.js and its controls and works offline.

## Surroundings replay

Open `artifacts/master_lab/manual01_map/surroundings.html` for the robot-relative
Drive renderer. Compare all shares the camera and timestamp between four panes.
Use the dropdown to expand one style. Toggle Saved map and Recorded LiDAR separately. The grey map
uses 4.5 cm display cells and the colored layer samples up to 3,000 returns
per displayed scan. Both layers show heights from 6 cm to 2.15 m. The
recorded layer uses the static mount and mid-scan pose, so motion during a
scan may cause slight offsets relative to the deskewed master. Playback skips
long gaps in the selected poses and ends at the last synchronized sample.
The replay has no robot connection. It does not supply clearance measurements.

Enhanced points face the camera. Surfels orient each disk using a local plane
fit within 10 cm. Both discard samples with fewer than five neighbours including
the point itself. Architectural mesh fits shared vertical planes across height
bands at arbitrary yaw. The mesh covers supported cells, with 12 cm horizontal
and 15 cm vertical resolution. A box can extend to a cell boundary, so use
the full cloud for measuring openings. Hybrid Reality fits 53 ochre horizontal
patches between 36 cm and 1.15 m on the manual lab pass. These can include
desks, seats and shelves. The fits do not identify individual objects. Use
Cutaway to fade the robot sightline and trim tall geometry in overhead view.

Differences highlights repeated discrepancies in pink. For this drive, 57 of
784 sampled frames have at least one qualifying cluster. A return must be
within 5 m, at least 12 cm high, over 18 cm from the sampled display map,
and share an 18 cm cell with two other discrepant returns. The same cell
must have been flagged by at least one return in the preceding sample less
than 650 ms earlier. This is a same-session diagnostic. Occlusion, cropping
and motion during acquisition can all cause discrepancies.

In an earlier headless Chrome test of the original viewer on Intel UHD graphics, median synchronous
render times at 720 by 400 were 9.6 ms for enhanced points, 6.4 ms for surfels,
6.5 ms for architecture and 7.7 ms for hybrid. Each style used two warmups and
seven draws at the initial pose with a one-pixel readback. The small sample
and variable timing do not establish a reliable speed ranking. The in-view
CPU timings measure render submission only. FPS covers the combined display.

Rebuild with Node 24 from the workspace root after generating the display copy.

```bash
node scripts/lab_surroundings.cjs artifacts/master_lab/manual01
node tests/web/survey_layer_check.cjs
node tests/web/lab_surfaces_check.cjs
node scripts/check_survey.cjs artifacts/master_lab/manual01
```

## Apartment and controlled changes

Use separate names for the clean reference and changed pass. Start mapping
once and keep the same SLAM session running for both recordings. Keep the
robot parked while changing the scene. Measure a doorway and wall span
for an independent scale check. Record a loop that sees the same open floor
from both directions. Pick one visible patch of empty floor for a box, outside
the driving path. Note its location, dimensions and the time of the change.
Leave other objects in place. Replay a similar route for the second recording.

1. On the Jetson use `bash scripts/record_lab.sh apartment_ref` during the
   reference drive. Save the GUI map as `apartment_ref`, then close the recorder.
2. After placing the box, use `bash scripts/record_lab.sh apartment_box`.
   Save the second GUI map under its own name and close the recorder.
3. Rebuild each closed bag into its own sibling directory ending in `_map`
   using the offline build commands below. Keep both datasets under
   `artifacts/master_lab`. Copy the reference PGM and YAML there too.
4. From the workspace root on the laptop, check and compare the two runs.

```bash
node scripts/check_survey.cjs artifacts/master_lab/apartment_ref
node scripts/check_survey.cjs artifacts/master_lab/apartment_box
node scripts/lab_crop.cjs artifacts/master_lab/apartment_ref_map artifacts/master_lab/apartment_ref.yaml
node scripts/lab_surroundings.cjs artifacts/master_lab/apartment_box artifacts/master_lab/apartment_ref_map --same-session
```

Use `--same-session` only when both passes share map coordinates. Check
alignment on unchanged walls before interpreting alerts. After a restart,
provide a verified alignment JSON from the reference to the query instead.
The two lab passes use the following sequence.

```bash
node scripts/lab_crop.cjs artifacts/master_lab/lab01_map artifacts/master_lab/lab_master_1214_b.yaml
node scripts/lab_surroundings.cjs artifacts/master_lab/manual01 artifacts/master_lab/lab01_map artifacts/master_lab/compare.json
```

Open `comparison.html` in the second run's map folder. Next mismatch pauses
at a candidate. The matching JSON lists times and return counts. Cross-pass
comparisons require at least five reference floor samples in the 15 cm tile
under each candidate. This suppresses missing coverage but can miss changes
under furniture. This comparison only checks additional returns. It does not
infer removed objects. On the lab passes the filter reduced flagged frames
from 514 to 206 out of 784. No labeled changes exist for those runs.

## What to use

All paths below are relative to `artifacts/master_lab/`.

| File | Use |
| --- | --- |
| `manual01_map/lab.ply` | Full reconstruction, binary little-endian XYZ in metres in the manual SLAM map frame |
| `manual01_map/display/lab.ply` | Display copy limited to the map rectangle and a ten-cell margin around known cells |
| `manual01_map/poses.csv` | Selected timestamp, x, y, yaw in radians after local refinement |
| `manual01_map/slam.csv` | Corresponding poses before refinement |
| `manual01/` | ROS 2 Humble bag, six SQLite segments and metadata |
| `lab_master_1214_manual.yaml` | Navigation grid with companion PGM, posegraph and data files. Also saved on the robot under the same name |
| `lab01_map/` | Earlier aisle run from a separate SLAM session |
| `compare.json` | Rigid planar transform from aisle to manual coordinates and cross-pass checks |
| `manual_checksums.txt`, `nav_checksums.txt` | SHA-256 manifests from the robot |

The data is local. The earlier raw aisle recording remains on the robot in
`~/x3_ws/artifacts/master_lab/lab01`. Its recorder exited during a live database
read after the aisle drive. All four segments passed SQLite quick checks and
ROS bag reindexing restored the metadata. A short stationary diagnostic bag
named `lab02` was excluded. The manual run followed a service restart.

## Interpretation

The manual recording lasted about 350 seconds with 3,491 raw scans and
70,028 Livox IMU samples. The reconstruction transforms raw per-point timestamps
using the static mount, planar odometry and SLAM corrections. It limits repeated
stationary frames and reserves every tenth selected scan for validation.
It adjusts local planar poses over overlapping 3D submaps, including revisits.
It retains the mean position of cells with at least three returns at 2 cm spacing.
The IMU is archived for future reprocessing. This version assumes level floors.

The 2,341 fitted scans contributed 41,941,699 filtered returns, producing
2,318,041 points. The path estimate is 36.25 m. The nearest-point residual
on sampled returns from 260 reserved scans between 0.1 and 2.5 m high was
1.03 cm median and 2.63 cm at the 95th percentile. These scans contributed
to live 2D SLAM, so this measures reconstruction consistency.

The separate aisle cloud was aligned to the manual cloud using alternating
one-metre tiles. Of 195,845 test points in the other tiles between 0.1 and
2.4 m high, 99.69% were within 5 cm of the manual map. That comparison
covers overlapping geometry only. It does not measure completeness.

For absolute validation, independently measure wall-to-wall spans in both axes,
a doorway width and one long diagonal. Compare the same physical faces at the
same height. Glass, moving people, occlusion and returns through openings may
leave artifacts. The display crop is a convenience for visualization. Keep
navigation and live clearance independent of this static geometry.

## Repeat a survey

With an updated checkout on the Jetson, start SLAM in the GUI and run
`bash scripts/record_lab.sh lab_run_02` from the workspace. Verify subscriptions
and scan health before supervised Auto-Explore or manual driving. Save the
navigation map in the GUI and close the recorder with Ctrl+C. Never query an
active recording database. Use a unique run name per SLAM session.

## Offline rebuild

Use the sourced ROS 2 Humble workspace on the Jetson with NumPy and SciPy.
The scripts read closed bags directly and publish no ROS messages.

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
source ~/ws_livox/install/setup.bash
cd artifacts/master_lab
OPENBLAS_NUM_THREADS=1 python3 ../../src/tools/lidar/build_lab_map.py manual01 rebuild
OPENBLAS_NUM_THREADS=1 python3 ../../src/tools/lidar/compare_lab_passes.py lab01_map rebuild
```

From the workspace root on the laptop, regenerate the default display with Node.js.

```bash
node scripts/lab_crop.cjs artifacts/master_lab/manual01_map artifacts/master_lab/lab_master_1214_manual.yaml
node scripts/lab_viewer.cjs artifacts/master_lab/manual01_map/display
```

For ROS playback, use a separate offline ROS domain with no hardware bridges.
The bag includes recorded velocity commands. Restrict playback to sensor topics.

```bash
unset ROS_DISCOVERY_SERVER FASTDDS_DEFAULT_PROFILES_FILE FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
ros2 bag play artifacts/master_lab/manual01 --topics /livox/lidar /livox/imu /odom /tf /tf_static /scan /map
```

## Review changed objects offline

For two surveys that share a continuous SLAM frame, rebuild the comparison with

```powershell
node scripts/lab_surroundings.cjs artifacts/master_lab/apartment_changes artifacts/master_lab/apartment_ref_map --same-session
node tests/web/survey_objects_check.cjs
```

Open `objects.html` in the second survey's generated map directory. Select a group
to inspect its shape and jump to its best recorded view in `comparison.html`.
`objects.json` records the groups, proposed matches and display edits.

Groups A and B contain reference and second-pass points respectively with no
neighbor within 6 cm in the other cloud. Dense neighboring voxels form groups
of at least 100 points. Occlusion and alignment errors can produce groups too.
Shape descriptions are geometric hints. Pairing requires a score of at least
0.72 and a lead of at least 0.10 over any competing match on either side.

Apply relocation previews a separate display copy using the entire second pass.
Both groups must be at least 12 cm thick and have evidence in at least 10 frames.
At least 60% of sampled cells per group need support in three or more frames.
Rays passing through old locations count toward removal and repeated endpoints
support additions. The original map and navigation data stay unchanged.

Select a thin sheet to see a face-on view of the surrounding plane. The
inspector grows connected 8 cm cells within 3.5 cm of the fitted plane.
Gray squares have at least three samples in each survey. Color means the
other survey lacked that support. Connected surfaces can include nearby
walls or doors, so the spans do not establish an object's dimensions.

Unmatched low objects have a list of partial fits. The two percentages
show how much of the earlier and later shape overlapped after rotating
and shifting them horizontally. Clearance indicates how much of the
earlier location was traversed by second-pass rays. Neither the plane
view nor partial fits authorize display edits.

### Confirmed replacements

Keep local annotations in the second map directory as `object_labels.json`.
Set `reference` to the first map directory name. Each item in `entries` has a
`label` and an `observations` array. Copy each observation's `id`, `count` and
`origin` from `objects.json`. Use the old and new observations in that order
to confirm a move. A separate entry with one new observation can set
`replaces` to the old ID when another surface occupies the vacated area.
Rebuild the replay after editing. Stale group signatures stop the build.

Confirmed moves take precedence over conflicting automatic matches and
still require repeated evidence. With at least 90% clearance and a supported
replacement, the preview also retires exact millimetre matches to old
samples hidden by the replacement. Supported replacement points have first
choice of empty display cells. Inspect `display.removedBy` and `display.addedBy`
for the counts. Unobserved parts of the replacement are left unfilled.

### Drive Surroundings

The replay generator also writes `comparison.survey.json` for two passes or
`surroundings.survey.json` for one. Open the HTTP-served GUI, expand
**Surroundings → Layers & metrics → Saved survey**, and choose the local file.
With the robot stationary and LiDAR streaming, select **Align to LiDAR**.
Check that the blue points line up with several distinctive live surfaces.
Unload if the fit looks wrong. Repetitive layouts can yield a false match.

**Apply relocations** switches between the saved point sets. Highlight draws
a box at a group's recorded position. Alignment always uses the latest
available survey geometry. Overlap measures sampled points near saved cells,
not the probability of a correct pose. The browser keeps the file in memory
and sends no survey data to navigation. Stale or discontinuous poses and low
overlap hide the overlay and require realignment. Search targets small indoor
maps and skips maps with over 18,000 candidate translation cells.

Run the optional recording check with
`node tests/web/survey_live_check.cjs artifacts/master_lab/apartment_changes_map`.

In **Reality view**, **Reality: saved walls + furniture surfaces** draws fitted
walls in blue and measured horizontal furniture surfaces in amber. A single
object can have many fitted sections. Unfitted details remain visible as
points. Turn this option off to inspect all saved points. The separate live
wall and furniture control can be switched off if the layers overlap.
**Apply relocations** changes the fitted geometry along with the point cloud.
For older point-only files, rerun the replay generator to include surfaces.
