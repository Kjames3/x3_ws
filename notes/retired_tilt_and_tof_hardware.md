# Retired hardware: tilting lidar, ToF arrays, ICM IMU

Moved from CLAUDE.md on 2026-12-26. None of this is on the X3 v2 robot. Read it before remounting any of these parts.

### Tilting Lidar Mount

The tilt axis is a **Dynamixel XL430-W250-T (id 1, fw 50)** on an
**OpenRB-150** (`2f5d:2202` → `/dev/openrb150`). It has its own supply; XL430
stall current exceeds 800 mA, so it is never on the Orin 40-pin 5 V rail.

> **The LX-16A is RETIRED.** It, `/dev/lx16a`, `deploy/udev/62-lx16a.rules`,
> `src/lidar_tilt.py`, `x3_lidar_home.service` and
> `config/lidar_tilt_calibration.json` are all historical. Do not reason about
> the tilt axis from them — the counts scale, the port, the units and the
> calibration file are all different now. `src/lx16a_servo.py` is kept only for
> the bench. Background in `notes/dynamixel_servo_history.md`.

```bash
python3 src/dynamixel_tilt.py --status      # read-only (does NOT drop torque)
python3 src/dynamixel_tilt.py --calibrate   # store current position as level
python3 src/dynamixel_tilt.py --home        # drive back to level
python3 src/tools/calibration/dynamixel_setup.py --commission # bench tool: identify/set-id/zero/sweep
```

Calibration lives in `config/lidar_tilt_calibration_dynamixel.json`.
X-series position is **0–4095 over 360° (11.378 counts/deg)** — neither the
LX-16A's 4.167 nor the YB-SD15M scale `Rosmaster_Lib.__arm_convert_angle`
assumes. Zero is the user's **hand-levelled 2032, not 2048**; do not "fix" it.
`tolerance_counts` is 12 because the residual ~10-count error is **backlash,
not PID droop** — do not tune gains, approach from a consistent direction.
Never set the EEPROM Homing Offset: Goal Position stays clamped to 0..4095 *in
the offset frame*, silently halving the reachable arc.

`x3_dynamixel_tilt_home.service` homes the mount at boot, ordered before
`x3_server` (`x3_lidar_home.service` is disabled). `x3_server` also homes on
startup, because a restart while tilted used to gate `/scan` off forever.

Two traps for any new X-series code:
- **The Moving flag (addr 122) lags the Goal Position write**, so "poll until
  not moving" returns before motion starts and looks exactly like a stalled
  servo. Judge arrival on position error with a grace period.
- The GUI 3D sweep is **ping-pong, not sawtooth** (`lidar_scan_loop` reverses
  `sweep_dir` at the ends). `tilt_direction` is **+1** (increasing counts =
  nose DOWN). A -1 was briefly recorded on 2026-09-04 from a forward-sector
  floor-range test that mistook raw laser +X for robot forward (`laser_joint`
  has yaw=pi); it is **wrong**. The settling evidence is a single-run A/B in
  `artifacts/deskew-2026-09-04/sign_comparison.npz`, which stores the same
  returns transformed both ways: -1 puts 13.7% of returns up to **2.4 m
  underground** and finds no ceiling, while +1 puts the floor at z~0 as the
  scene's tightest plane (std 0.041 m) and a ceiling at +2.97 m. Do not
  re-derive this sign by comparing a +30 station against a -30 one — a global
  flip only swaps which physical station gets the label, so both look
  sensible. The +1 recorded for the retired LX-16A is a coincidence, not
  evidence; it does not carry over.

**The Rosmaster and the LX-16A bridge were both CH340s (`1a86:7523`) with no
serial number**, so `/dev/ttyCH341USB0` and `USB1` swapped with enumeration
order; the `/dev/rosmaster` symlink keys on chip revision (`bcdDevice` 8134 vs
8133) to pin it. The OpenRB-150 has a real USB serial number and needs no such
trick — but keep the rule in mind before adding any further CH340 device.

### Dual ToF arrays (VL53L5CX, front bumper)

Upper array pitched **15°** down, lower **40°**, one I2C bus each on a
**Teensy 4.1** (`scripts/teensy_tof_test/teensy_tof_test.ino`, 8x8 @ 15 Hz)
that streams NDJSON over USB to **`/dev/teensy_tof`** (`deploy/udev/65-teensy-tof.rules`;
`ttyACMn` swaps with the OpenRB-150). Sensors run off a separate 3.3 V buck with
a common ground. `server_x3.py` owns the port (`TeensyToFArrays`), feeds the GUI,
publishes `/tof/{upper,lower}/points` (raw) and `/tof/{upper,lower}/obstacles`
(what the CBF and the local costmap use), and adds the obstacles to the CBF.
`tof_node.py` / `src/tools/hw_tests/tof_array.py` are the old single-sensor i2c-1 bench path.

- **Heights are judged along each zone's LOWEST ray**
  (`tof_geometry.zone_low_edge_points`). A zone grazing the floor reports the
  near end of its floor strip; on the centre ray the upper array's row 3 fakes
  a 6 cm edge at ~0.64 m. Plus 3-frame per-zone persistence for crosstalk ghosts.
- **The base driver adds ~0.14 m/s** (`min_pwm` 28 at 200 PWM per m/s) to any
  nonzero command. The CBF output is re-checked at the executed speed
  (`_limit_for_deadband`); shrinking a small command otherwise does nothing.
- Coverage is a **height** gap, not a distance band: objects >= 6 cm are caught
  from the bumper out to 0.5 m (the upper array sees their tops). The lower
  array sees only the bottom ~3 cm of anything, and its 5.6° zones blend a
  small object with the floor (a 3 cm block reads 1–1.7 cm tall), so it also
  uses a **floor-deficit test**: a zone is an obstacle when it reads > 12 mm
  shorter than its bare-floor depth in `config/tof_floor_baseline.json`
  (bare floor stays within 6 mm; the 3 cm block shortened zones 16–41 mm).
  Frames where the median zone shifts > 10 mm are skipped as chassis tilt.
  Drive-tested: a 3 cm block, sandals, shoes and a folded towel all stopped
  the robot short. **Re-record the baseline** with `src/tools/calibration/tof_floor_baseline.py`
  (robot still, clear floor) after touching the bracket or on a very
  different floor; `--tof-baseline PATH` selects a per-floor copy
  (`tof_floor_baseline_{apartment_wood,lab_carpet}.json`) and a missing file
  degrades to the height test. Wood vs lab carpet differ by only 1–4 mm
  (under the 12 mm threshold), but carpet returns all 64 zones where wood
  loses the far row, so it detects slightly earlier.

### ICM-42688-P IMU

- IMU heading comes from the **ICM-42688-P** on i2c-7 @ 0x68 (shares pins 3/5 with
  the INA226 @ 0x40), `use_external_imu_yaw: True`. Keep `aaf_bandwidth_hz` at 42,
  or wheel vibration aliases in. Its SPI path is defective on that breakout; don't retry it.
