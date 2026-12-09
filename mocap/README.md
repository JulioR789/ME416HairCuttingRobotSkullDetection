# mocap/ — OptiTrack motion capture for the ME416 haircut robot

OptiTrack (Motive 3.4, NatNet unicast over Wi-Fi) tools: log rigid bodies, calibrate tool tips,
register the skull mesh (`../output/safe_skull_boundary.stl`) to the safety-glasses rigid body,
and stream the Flowbee's cutting point into the simulator (`../simulate_haircut.py`).

## Status (read first)

* **The calibration stick is the pointer.** Motive body 23 'CalibrationStick'
  (`rigid_bodies: pointer: stick`): 5 markers, Motive's pivot on the tip marker (marker 5), so the
  tip is the body origin (`calib/stick_tip.json`, from `pivot_calibrate.py --name stick --from-motive`).
  9.3 mm tip marker, probe radius 4.65 mm. The Flowbee marker tree (body 24, tip on marker 3,
  15.6 mm ball, radius 7.8) is still set up in `pointer_tools: flowbee`; set `pointer: flowbee`
  to use it instead. The probe radius follows the pointer automatically and is stored in each session.
* **Head mesh: Bennet1.** `meshes/bennet1/` is fit_skull.py's output for Bennet1's photos
  (2026-12-07: `safe_skull_boundary.stl`, +3 mm scalp offset, with its clicks and SDF metadata);
  `calib/bennet1/` holds the landmarks and un-offset skin mesh `landmarks.py` made from it.
  `config.yaml` points at these. For another person, fit their photos with `../fit_skull.py`, point
  `paths.boundary_stl` at the new STL (and `paths.landmarks` / `paths.skin_mesh` at new files), and re-run `landmarks.py`.
* **Registration is provisional.** With the Flowbee as the pointer its markers sit next to the
  glasses' markers and Motive confused them; the last registration failed its quality checks.
  Treat any skull <-> glasses alignment made with the Flowbee as approximate, and redo it with the stick.
* The glasses body (SafetyGlasses, Streaming ID 30; 23 before 2026-12-07) still has two nearly equal
  marker distances (now 1-2 = 36.73, 2-3 = 36.68 mm; before 1-3 = 37.19, 1-4 = 37.22 mm),
  which hurts its tracking; marker 4 is being moved outward.

## Setup

1. Python 3 with `pip install -r requirements.txt` (numpy, scipy, trimesh, PyYAML, matplotlib).
   `register_mocap.py collect` reads keys with `msvcrt`, so live registration is Windows-only.
2. **NatNet SDK (not in git):** download OptiTrack's NatNet SDK 4.5.1 and unzip it so this file
   exists: `mocap/vendor/natnet_sdk_4.5.1/NatNetSDK/Samples/PythonClient/NatNetClient.py`.
   Only the live tools need it; the tests and `mocap_to_sim.py --demo` don't.
3. `config.yaml`: set `natnet.server` to the Motive PC's IP and check the rigid body IDs.
4. `python landmarks.py` once (writes `calib/mesh_landmarks.json`, `calib/skin_mesh_from_stl.stl`
   from the STL); re-run it whenever `../output/safe_skull_boundary.stl` changes.
5. `python -m pytest tests` (about 2-3 minutes) should pass.

## Simulator integration (`mocap_to_sim.py`)

```
python simulate_haircut.py                 # repo root, terminal 1 (http://127.0.0.1:8050)
cd mocap
python mocap_to_sim.py --demo              # terminal 2, no Motive: fake clipper sweeps the head
python mocap_to_sim.py                     # live: needs calib/T_mesh_glasses.json (register_mocap.py)
```
Then tick **Mirror Clipper Mocap** in the simulator. Per frame it maps the Flowbee cutting point
(`calib/flowbee_connector.json`) -> Motive world -> glasses frame -> STL frame (`T_mesh_glasses`)
-> simulator frame (the simulator subtracts the STL's vertex mean) and POSTs
`{x, y, z, nx, ny, nz}` to `/api/mocap`: the nearest point on the boundary surface and its
outward normal (the true gap is printed; `--no-snap` sends the raw point). Nothing is sent while
either body is untracked, so the clipper freezes rather than jumping.

**Caution:** the simulator turns every received pose into an actuator command for that zone. With
an ESP32 connected and actuator mirroring on, mocap poses move the real actuator.

Not handled yet: head motion is compensated (the point is expressed in the glasses frame), but the
Flowbee's own orientation is only used for the cutting point, not sent as the clipper axis.

| File | What it is |
|---|---|
| `config.yaml` | IPs, **rigid body IDs** (glasses, flowbee, pointer), file paths, thresholds |
| `mocap_logger.py`, `mocap_stats.py` | CSV logger and stats (unchanged usage) |
| `natnet_live.py` | live NatNet connection shared by the logger and the tools |
| `mocap_io.py` | CSV loading (sorted by frame, duplicates dropped, metres → mm), pose math |
| `pivot.py` + `pivot_calibrate.py` | pivot calibration library + command |
| `landmarks.py` | mesh landmarks + un-offset skin mesh from Julio's STL; loads his future `registration_landmarks.json` |
| `registration.py` + `register_mocap.py` | head-mesh ↔ glasses registration library + command |
| `mocap_to_sim.py` | streams the Flowbee cutting point into `../simulate_haircut.py` (`POST /api/mocap`) |
| `tests/` | synthetic tests: `python -m pytest tests` (about 2-3 minutes) |
| `vendor/` | NatNet SDK goes here (not in git, see Setup) |

Conventions: all math is in **mm**. World = Motive's frame (Y up). A rigid body pose maps
body → world: `p_world = R p_body + t`.

**Laptop IP:** `natnet.client: auto` in `config.yaml` uses whichever address of this laptop
routes to the Motive PC, so a new Wi-Fi address doesn't break anything. A fixed IP still
works, but if it isn't this laptop's address the tools now say so and print the right one.
(Before this fix, OptiTrack's NatNetClient.py reported the failed socket bind with a print
that was hidden, then called `sys.exit(1)`, so the tools exited silently with code 1.)

## 0. Set the rigid body IDs

In Motive, select each rigid body and copy its **Streaming ID** into `config.yaml` →
`rigid_bodies` (`glasses`, `flowbee`, `stick`, `pointer`). They are set for the current lab setup
(glasses 30, Flowbee 24, stick 23, pointer = the stick); re-check them whenever a body is re-created.
An ID set to `null` makes a tool stop and ask rather than guess. ID 22 was only the test body, so don't copy it in for
the glasses. Every command also accepts `--id`.

## 1. Pivot calibration (`pivot_calibrate.py`)

1. Put the tool tip in a small dimple that can't move (a centre-punch mark in a block
   taped to the table works).
2. Rotate the rigid body around the tip in a **cone**: tilt it about 30–45° in every
   direction, not just twisting or swinging it. Do this for 15–20 s.

```
python pivot_calibrate.py --name pointer --live 20                 # record from Motive, then solve
python pivot_calibrate.py --name pointer --csv logs\mocap_X.csv    # solve a mocap_logger.py CSV
python pivot_calibrate.py --name flowbee --id 7 --live 20          # any tool / ID
```

- **Output:** `calib\<name>_tip.json` holds the tip in the body frame, the pivot in the
  world frame, the RMS, the rotation spread and any warnings. Per-frame residuals go to
  `calib\<name>_tip_residuals.csv`.
- **Live mode** also saves the raw recording to `logs\pivot_<name>_<time>.csv`, so you can
  re-solve it with `--csv`.
- **Which frames are used:** frames with `tracking_valid = 0` are dropped. Frames whose
  residual is above max(2 mm, 4× median) are then dropped once, and the solve is repeated.
- **Warnings:**
  - rotation spread under 30°;
  - nearly all rotation about one axis (the tip's position along that axis is then
    undetermined);
  - RMS over 1 mm.
- **Good result:** RMS of a few tenths of a mm.
- **Re-calibrate** whenever the rigid body is re-created, or its pivot is moved in Motive.

**Tip = one of the body's own markers (no pivoting).** If the tip is the center of one of
the rigid body's markers, read it from Motive's rigid body definition instead:

```
python pivot_calibrate.py --name pointer --from-motive              # automatic (rule below)
python pivot_calibrate.py --name pointer --from-motive --marker 3   # a specific marker (numbered as printed)
```

Automatic rule: if a marker is within 2 mm of the rigid body origin, Motive's pivot has
been put on the tip ball, so the tip is `[0, 0, 0]`. Otherwise it's the marker farthest
from the origin. If you move the pivot in Motive, re-run this.

It prints every marker's offset and distance from the origin, and compares them with any
earlier pivot result in `calib\` (warning if that run pivoted about a different marker).
It writes `calib\<name>_tip.json` in the same format, with `"source"` saying it came from
the Motive definition and `"rms_mm": null`. Re-run it if the body is re-created in Motive.

## 2. Mesh landmarks (`landmarks.py`, once per head fit)

```
python landmarks.py            # writes calib\mesh_landmarks.json and calib\skin_mesh_from_stl.stl
python landmarks.py --check path\to\registration_landmarks.json   # print any landmark file
```

**How it works:** `fit_skull.py` writes the STL with `process=False`, so its triangles are
FLAME's faces in FLAME's order. That gives back every FLAME vertex in the STL's mm frame,
and the repo's own landmark rules can be reused:

| landmark | definition | exact or approximate |
|---|---|---|
| `left_tragus`, `right_tragus` | front-most vertex of FLAME's `left_ear`/`right_ear` mask (fit_skull.py) | repo rule. Left = the **wearer's own** left (FLAME +x) |
| `nape` | fit_skull.py's `nape_idx` rule (midline, lower hairline) | repo rule |
| `nose_tip` | MediaPipe landmark **4** via the repo's embedding | repo embedding. Landmark 1 is not in its 105 points |
| `chin` | most forward midline point 5–30 mm below the lips (soft-tissue pogonion) | **APPROXIMATE, my rule.** MediaPipe 152 is not in the repo's embedding. Weight 0.25 in the fit; `--skip chin` leaves it out |

**Skin mesh:** the STL has the +3 mm scalp offset, but the pointer touches skin.
`landmarks.py` rebuilds the un-offset mesh **exactly**:
- About 3200 of the 5023 vertices were not moved by the offset.
- The exported mesh is linear in FLAME's 20 shape components, so a least-squares refit on
  those vertices recovers all of them.
- **Check:** re-applying fit_skull.py's offset reproduces the STL to 0.0002 mm.

**When Julio exports official files:** set `paths.landmarks` to his
`registration_landmarks.json` and `paths.skin_mesh` to his un-offset mesh. The loader
accepts:
- `{"landmarks": {name: [x,y,z]}}`, or plain `{name: [x,y,z]}`;
- per-landmark `{"position_mm": [...]}`;
- a list of `{"name", "position"}` entries;
- `"units": "m"`;
- loose names such as "Left Tragus", `tragus_left`, `pronasale`, `pogonion`.

## 3. Registration (`register_mocap.py`)

Needs `calib\pointer_tip.json` (step 1) and the files from step 2.

**Ball-tipped pointer (`probe_radius`).** If the pointer's tip is a marker ball (the stick's is 9.3 mm,
radius 4.65 mm), the pivot calibration finds the ball's **center**: pivot it seated in a
cup or countersink rather than a sharp dimple. The recorded points then sit one radius off
the skin. The radius is `probe_radius_mm` of the pointer's entry under `pointer_tools:` in
`config.yaml` (**0** for a sharp tip); `registration.probe_radius`, if set to a number,
overrides it. `collect` stores the radius in `session.json`, so `solve`, `check` and
`reg_view.py` replay each session with the radius it was recorded with (older sessions are
matched to a tool by their pointer's Streaming ID). The ball centers are fitted to the skin
mesh offset outward along its normals by the radius, both for the landmarks and for ICP. The
offset is scale x radius in the mesh frame. The radius is saved in `T_mesh_glasses.json`.
`collect` also checks the pointer's Motive name and, for `tip_at_origin` tools, that a marker
sits at the body origin. `verify` reports the gap between the ball
surface and the skin (0 = resting on it).
- In skin folds tighter than the ball (inside the ear, beside the nostrils) the ball can't
  reach the surface; ICP's outlier rejection drops those points, but trace on smooth,
  visible skin, never over hair (see Collect below).
- Ignoring a 6.35 mm ball (setting 0) makes the landmark scale about 9 % too small and
  puts the head about 11 mm off in the synthetic test, so the setting matters.
Result: `calib\T_mesh_glasses.json`, where `p_mesh = T_mesh_glasses @ [p_glasses, 1]` (mm).
`scale` > 1 means the mesh is bigger than the real head.

```
python register_mocap.py collect                         # live: landmarks, then trace, then solve
python register_mocap.py collect --skip chin             # same, without the approximate chin
python register_mocap.py solve sessions\reg_20261201_150000   # REPLAY from recorded CSVs (no room needed)
python register_mocap.py verify --landmark nose_tip      # live check: touch it again
python register_mocap.py verify --landmark nose_tip --csv sessions\verify_....csv   # replay check
```

**Left and right always mean the WEARER's own left and right** (the person in the chair),
never the operator's. Every prompt says so, for example: "Touch the wearer's LEFT tragus
(THEIR left ear ...)".

### Collect

**What you do:**
1. The wearer puts on the glasses. Wait until the pointer and glasses are both tracked.
2. For each landmark (nose tip, chin, wearer's left tragus, wearer's right tragus, nape):
   touch it with the pointer tip, hold still, and press **Enter**. Type **s** + Enter to
   skip one, or pass `--skip chin` to leave the chin out entirely.
3. Trace: keep the **console window focused**. Press **SPACE** to start recording and
   SPACE again to pause, while sliding the ball over **visible skin only**:
   - the forehead below the hairline;
   - both temples;
   - around and behind both ears;
   - both cheekbones;
   - the back of the neck below the hairline.

   **Skip the scalp and any hair.** A ball resting on hair sits a few mm above the skin,
   so those points skew the fit. Press **Q** to finish.

**What the tool does:**
- **Each touch:** records 0.5 s, averaged in the glasses frame, so head motion doesn't
  matter. A touch is rejected and repeated if the tip moved more than 1 mm, or if fewer
  than 10 frames had both bodies tracking-valid.
- **Trace keys:** they are read from this console's own input (`msvcrt`), so pressing
  SPACE in another window can't record points.
- **Running count:** a live count of traced points (after the 2 mm thinning that `solve`
  uses) updates while recording.
- **Below 1000 points:** the first Q only warns that at least 1000 are recommended; press
  Q again to finish anyway. The limit is `min_trace_points` in `config.yaml`.
- **Saving:** every touch and every recording segment is saved as a logger-format CSV in
  `sessions\reg_<time>\`, with a `session.json`. `solve` replays exactly this.

### Solve

1. **Landmark fit:** a weighted Umeyama similarity, which reports the scale.
   - Weights come from `registration.landmark_weights` in `config.yaml`. The default
     `{chin: 0.25}` counts the approximate chin a quarter as much; a weight of 0 ignores it
     in the fit but still prints its residual. The same weights apply to the ICP anchors.
   - It prints each landmark's residual and its leave-one-out residual.
   - A landmark is **flagged** if its residual is over 10 mm, its leave-one-out residual is
     over 20 mm, or exchanging it with another landmark makes the fit about 3× better
     (reported as "look SWAPPED").
2. **Scale guard:** if the landmark-fit scale is outside **0.97 to 1.03**
   (`scale_limits`), the result is **not saved**. It prints that the skull fit's scale is
   probably wrong and should be fixed in `fit_skull.py` (the ID-card scale step), not
   corrected by registration.
3. **ICP:** traced points are thinned to one per 2 mm, then fitted to the skin mesh with
   point-to-plane ICP.
   - Outliers are ignored: points over 10 mm from the mesh, or beyond 3 robust sigmas.
   - The landmarks stay in as weak anchors (`landmark_anchor_weight: 0.5`). Without them
     the near-spherical scalp can rotate on itself.
   - Reports the ICP RMS, the number of points used, the final landmark residuals and the
     4×4.

**Not saved** when landmarks are flagged or the scale fails the guard. `--force` saves
anyway, and the JSON records `"forced": true` and `"scale_ok"`.

**Heads-up:** the current sample mesh in Julio's repo is about 67% of adult size (673.5 mm
per FLAME unit instead of about 1000). Against a real adult head, the scale guard will
refuse it until `fit_skull.py`'s scale is fixed.

### Check (visual)

```
python register_mocap.py check sessions\reg_20261205_152629
```

Replays a session and writes `check\landmark_only_{front,left,top}.png` and
`check\final_{front,left,top}.png` in the session folder: the traced points on the mesh,
colored by their signed distance to the ball-center surface (red = outside, blue =
inside), with each touched landmark joined to its mesh landmark. It also prints whether
`solve` would save. It never saves a transform.

**What `solve` checks before saving** (all on the final result, after ICP; limits in
`config.yaml`): the landmark-fit and final scale are both within `scale_limits`; no
landmark is flagged; every landmark ends within `final_landmark_max_mm` of its mesh
landmark (2x for down-weighted ones); ICP rotated no more than `max_icp_rotation_deg` away
from the landmark-only solution; and the surface RMS is at most `max_icp_rms_mm`. Before
this, only the landmark fit was checked, so a result whose surface fit had rotated 18 deg
away from the landmarks was saved (session `reg_20261205_152629`).

### Error view (interactive, `reg_view.py`)

```
python reg_view.py                                              # newest session with a trace
python reg_view.py sessions\reg_20261206_133022                    # radius from the session
python reg_view.py --transform calib\T_mesh_glasses.json         # judge a saved transform
```

Writes `<session>\check\error_view.html` (self-contained, opens in any browser) and opens it:

* **3D view** (rotate/zoom): the skin mesh with every traced point (ball center) colored by
  its signed distance to the ball-center surface. White = on target, red = outside (gap),
  blue = inside. Black lines join points more than 2 mm off (`--vec-mm`) to the surface;
  orange lines join each touched landmark to its mesh target, labelled in mm. Buttons
  switch between the landmark-only and final solutions.
* **Histogram** of signed distance for both solutions.
* **Time plot** of every trace sample's signed distance with the glasses' and pointer's
  Motive marker error on the same axis, to tell tracking glitches (spikes that line up)
  from a registration shift/rotation (red on one side, blue on the other) or a steady
  offset (one colour everywhere: wrong probe radius or scale).

The probe radius comes from the session (or its pointer tool); `--probe-radius` overrides it.
It never saves a transform.

### Marker visibility (`mocap_logger.py` + `marker_check.py`)

`mocap_logger.py` also writes `logs\mocap_<time>_markers.csv`: one row per rigid-body
marker per frame (marker 1..N in Motive's order, visible 0/1, position, residual). Turn on
Motive > Streaming > **Labeled Markers**. Then

```
python marker_check.py logs\mocap_<time>.csv            # glasses; --id N for another body
```

flags frames with orientation jumps > 5 deg, marker error > 1 mm, or ~180 deg flips, and
compares which markers were hidden in bad vs good frames. For the glasses as defined before 2026-12-07 (then body 23),
marker 2 hidden lets Motive fit markers 1, 3, 4 with 3 and 4 swapped (a 180 deg flip with
~0 error), because 1-3 and 1-4 are both ~37.2 mm.

### Verify

Maps the touched point into the mesh frame. It prints the error to the mesh landmark and
the distance to the skin surface.

### Expected numbers

From the synthetic tests (known pose, scale 1.03, 300 traced points):

| noise | traced points | angle error (median / worst of 20) | head position error (median / worst) | in spec (1 mm, 0.5°) |
|---|---|---|---|---|
| 1 mm RMS 3D (0.58 mm per axis) | 300 | 0.16° / 0.39° | 0.32 / 0.58 mm | 20/20 (same with chin weight 0.25) |
| 1 mm per axis (1.7 mm 3D) | 300 | 0.32° / 0.59° | 0.61 / 1.02 mm | 15/20 |
| 1 mm per axis | 1000 | 0.22° / 0.35° | 0.37 / 0.61 mm | 20/20 |

So trace generously; the collect step recommends at least 1000 points after thinning.

## Tests

```
python -m pytest tests -q
```

**Pivot:**
- recovers the tip within 0.5 mm with 0.1 mm / 0.05° noise;
- drops tracking-invalid frames and bumped outlier frames;
- warns about small or single-axis rotation;
- CLI on an out-of-order, duplicated CSV;
- live mode against a fake NatNet stream.

**Registration:**
- exact Umeyama, and the weighted version (a down-weighted chin pulls the fit less);
- 1 mm / 0.5° recovery over 20 seeds;
- swapped landmarks flagged (left/right tragus, nose/chin, chin/nape), and a single
  35 mm-off landmark flagged;
- full replay `solve` + `verify` from session CSVs;
- a swapped session is not saved;
- scale guard: a session at scale 1.10 or 0.90 is refused with the `fit_skull.py` message,
  and is saved with `--force`;
- `--skip chin`;
- prompts name the wearer's side;
- `collect` driven end to end with a fake stream and scripted console keys: SPACE toggle,
  running count, and the warning on the first Q below 1000 points.

**Also:** CSV sort/dedup, the logger against a fake stream, and the landmark geometry and
file formats.
