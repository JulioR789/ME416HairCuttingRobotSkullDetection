# ME416 Hair Cutting Robot — 3D Skull Detection, Zone Segmentation & Flowbee Simulator

Multi-view 3D head and skull reconstruction from four handheld smartphone photos (`Front.jpg`, `LeftSide.jpg`, `RightSide.jpg`, and `Back.jpg`), generating a metric 3D skull mesh (`.stl`), anatomical cutting-zone lookup tables, a compact `64×64×64` Signed Distance Field (`.bin`) for real-time microcontroller cutter boundary enforcement, and an interactive 3D browser simulator (`simulate_haircut.py`) modeling the Flowbee telescoping end-effector.

---

## Project Overview & Pipeline

1. **Multi-View Landmark & Anchor Alignment (`fit_skull.py`):**
   - Extracts 2D facial landmarks from `Front.jpg`, `LeftSide.jpg`, and `RightSide.jpg` using MediaPipe FaceLandmarker (`face_landmarker.task`).
   - Fits a symmetric, 20-component FLAME 3D head/skull model using perspective pinhole camera projection and per-view neck articulation (handling handheld selfie head turns).
2. **Metric Calibration & Safety Buffer:**
   - Uses a standard CR80 ID card (`85.60 mm` wide) held against the forehead in `Front.jpg` to scale the 3D mesh into real-world millimeters.
   - Applies a smooth `+3.0 mm` outward safety offset across the scalp (`FLAME_masks.pkl["scalp"]`).
3. **Cutting Zone Segmentation (`zones.py`) & Microcontroller Boundary Export:**
   - Partitions the fitted scalp into 7 anatomical zones (`NO_CUT`, `TOP`, `LEFT`, `RIGHT`, `BACK`, `NAPE`, and `EAR_GUARD`) with configurable target cut lengths.
   - Exports `output/safe_skull_boundary.stl`, `output/skull_sdf_64x64x64.bin` (`512 KB`), `output/skull_zone_64x64x64.bin`, and `output/skull_length_64x64x64.bin` for real-time ESP32-S3 lookup.
4. **Interactive 3D Flowbee Cut Simulator (`simulate_haircut.py`):**
   - Renders the fitted 3D skull, color-coded cutting zones, and 9,500 volumetric hair strands in a local Three.js web app.
   - Simulates the 7-stage rectangular telescoping shroud driven by a side-mounted 12V linear actuator (`30 mm/s` travel speed) and forked clevis bracket, dynamically extending or retracting to match each zone's target hair length and locking out over `NO_CUT` and `EAR_GUARD` regions.

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/JulioR789/ME416HairCuttingRobotSkullDetection.git](https://github.com/JulioR789/ME416HairCuttingRobotSkullDetection.git)
cd ME416HairCuttingRobotSkullDetection
pip install -r requirements.txt
```

### 2. Run 3D Skull Reconstruction & Zone Generation
Place four images inside `captures/` (`Front.jpg`, `LeftSide.jpg`, `RightSide.jpg`, `Back.jpg`) or use the included sample images, then run:
```bash
python fit_skull.py
```
*(Note: `model/face_landmarker.task` downloads automatically on the first run. To re-run without clicking points again, use `python fit_skull.py --clicks output/clicks.json`.)*

### 3. Interactive Calibration Clicks During Execution
When prompted by the OpenCV windows, click the two requested reference points and press **any key** to advance:
- **`LeftSide.jpg` & `RightSide.jpg`:** Click **(1)** the front ear notch (tragus, right in front of the ear canal) and **(2)** the back of the neck where the lower hairline ends.
- **`Back.jpg`:** Click **(1)** the outer middle edge of the left ear and **(2)** the outer middle edge of the right ear.
- **`Front.jpg`:** Click **(1)** the far-left edge and **(2)** the far-right edge of the ID card (`85.60 mm`).

---

## Interactive 3D Haircut Simulator (`simulate_haircut.py`)

Launch the browser-based 3D simulation to test zone detection, actuator stroke response, and cut profiles on the reconstructed skull:
```bash
python simulate_haircut.py
```
This starts a local server (`http://127.0.0.1:8050`) and opens the simulator automatically in your default browser. A full walkthrough recording is included in **`SimDemo.mp4`**.

### Simulator Features & Controls
- **Trackpad / Mouse Mode Toggle (`Spacebar` or Top Sidebar Button):** Switch between **Drag Clipper** mode (click and drag across the skull to steer the Flowbee shroud and trim hair) and **Rotate Camera** mode (click and drag to orbit around the head, plus `Front`, `Left`, `Right`, and `Back` quick-view buttons).
- **Live Actuator & Shroud Telemetry:** Displays the currently detected zone (`TOP`, `LEFT`, `RIGHT`, `BACK`, `NAPE`, `EAR_GUARD`, or `NO_CUT`), cutter state (`BLADE ACTIVE`, `ACTUATING STROKE...`, or `NO-CUT LOCKOUT`), real-time actuator stroke in `mm` and `inches`, and trimmed follicle count (`9,500` total strands).
- **Zone Cut Length Sliders & Hardware Toggles:** Adjust target cut lengths in inches per zone, set initial hair length (`2.20"` default), toggle realistic `30 mm/s` linear actuator speed vs. instant response, toggle Flowbee vacuum suction lift, or run an automated sweep with **Auto-Demo Pass** and **Reset Hair**.

---

## Repository Structure

```text
ME416HairCuttingRobotSkullDetection/
├── fit_skull.py             # Multi-view 3D skull fitting, overlay renderer, and SDF exporter
├── zones.py                 # Anatomical scalp segmentation and zone/length voxel grid exporter
├── simulate_haircut.py      # Interactive 3D browser simulator for the telescoping Flowbee end-effector
├── SimDemo.mp4              # Screen recording demonstrating full 360° zone trimming & safety lockouts
├── requirements.txt         # Python dependencies (torch, mediapipe, opencv-python, trimesh, scipy, numpy)
├── captures/                # Input smartphone images (Front.jpg, LeftSide.jpg, RightSide.jpg, Back.jpg)
├── model/                   # FLAME template (generic_model.pkl), masks (FLAME_masks.pkl), & MediaPipe embedding
└── output/                  # Generated STL mesh, 512 KB SDF/zone binaries, JSON metadata, and overlays
```

---

## Cutting Zones (Flowbee)

`zones.py` runs at the end of `fit_skull.py` and splits the fitted scalp into haircut zones, each with its own target hair length (Flowbee spacer / actuator setting). Boundaries follow the fitted anatomy:

| id | Zone | Boundary | Default |
|---|---|---|---|
| 0 | `NO_CUT` | face, forehead, ears, neck below the nape hairline (plane through the clicked nape point and both ear lobes) | no cut |
| 1 | `TOP` | surface tilted > 25° upward (parietal ridge) + front hairline | 25 mm |
| 2 / 3 | `LEFT` / `RIGHT` | subject's left / right, in front of the back edge of the ear | 12 mm |
| 4 | `BACK` | behind the ears, above tragus height | 12 mm |
| 5 | `NAPE` | behind the ears, below tragus height (taper) | 6 mm |
| 6 | `EAR_GUARD` | 10 mm band around each ear | no cut |

Edit **`zones_config.json`** (created on first run) to change lengths, enable/disable zones, or move boundaries (`top_min_elevation_deg`, `back_plane_offset_mm`, `nape_top_offset_mm`, `ear_guard_mm`). Lengths are blended over `blend_mm` across zone borders so the actuator steps smoothly.

> Note: `LeftSide.jpg` (nose pointing image-right) shows the subject's **right** side, so it is coloured `RIGHT`.

**Outputs** (same 64³ grid, origin, step and index order as the SDF — `flat = ix*N*N + iy*N + iz`):
- `output/skull_zone_64x64x64.bin` — `uint8` zone id per voxel (nearest scalp surface)
- `output/skull_length_64x64x64.bin` — `uint8` blended target length in mm, `255` = do not cut
- `output/skull_zones_meta.json` — zone table, areas, landmarks
- `output/skull_zones.ply` — colour-coded mesh (MeshLab / Blender)
- `output/zones_{front,left,right,back}.jpg` — zone overlays for checking boundaries

**Firmware lookup per cutter position:** `sdf <= 0` → retract; `length == 255` → trimmer off; otherwise set the spacer/actuator to `length` mm.

---

## Model Attribution & Citations (FLAME)

This project builds upon the **FLAME** (*Faces Learned with an Articulated Model and Expressions*) 3D head model and PyTorch framework developed by the Max Planck Institute for Intelligent Systems.

- **FLAME Project Page & License:** [http://flame.is.tue.mpg.de/](http://flame.is.tue.mpg.de/) (Available under the [Creative Commons Attribution 4.0 License](https://creativecommons.org/licenses/by/4.0/)).
- **Landmark Embedding:** [RingNet Project](https://github.com/soubhiksanyal/RingNet/tree/master/flame_model).

```bibtex
@article{FLAME:SiggraphAsia2017,
  title   = {Learning a model of facial shape and expression from {4D} scans},
  author  = {Li, Tianye and Bolkart, Timo and Black, Michael. J. and Li, Hao and Romero, Javier},
  journal = {ACM Transactions on Graphics, (Proc. SIGGRAPH Asia)},
  volume  = {36},
  number  = {6},
  year    = {2017},
  url     = {[https://doi.org/10.1145/3130800.3130813](https://doi.org/10.1145/3130800.3130813)}
}
```

```bibtex
@inproceedings{RingNet:CVPR:2019,
  title     = {Learning to Regress 3D Face Shape and Expression from an Image without 3D Supervision},
  author    = {Sanyal, Soubhik and Bolkart, Timo and Feng, Haiwen and Black, Michael},
  booktitle = {Proceedings IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)},
  month     = jun,
  year      = {2019}
}
```
````[cite: 64]

---

## Motion Capture (`mocap/`)

OptiTrack tools that register this skull mesh to a safety-glasses rigid body and stream the tracked
Flowbee cutting point into the simulator (`POST /api/mocap`, the "Mirror Clipper Mocap" mode).
Try it without Motive: run `python simulate_haircut.py`, then `cd mocap && python mocap_to_sim.py --demo`.
Setup, status and limitations: [`mocap/README.md`](mocap/README.md).
