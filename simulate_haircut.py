import os
import json
import pickle
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
import numpy as np
import trimesh

STL_PATH = "output/safe_skull_boundary.stl"
MASKS_PATH = "model/FLAME_masks.pkl"
PORT = 8050


def build_head_and_zones_json():
    """
    Loads the fitted metric skull STL and assigns each vertex to one of the 7 zones:
      0: NO_CUT (Face / Neck)
      1: TOP
      2: LEFT
      3: RIGHT
      4: BACK
      5: NAPE
      6: EAR_GUARD
    """
    if os.path.exists(STL_PATH):
        mesh = trimesh.load(STL_PATH, process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
    else:
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=85.0)
        mesh.vertices[:, 0] *= 0.88
        mesh.vertices[:, 1] *= 1.18
        mesh.vertices[:, 2] *= 1.05
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)

    verts = verts - verts.mean(axis=0)
    normals = mesh.vertex_normals.astype(np.float32)

    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)
    nx = (verts[:, 0] - vmin[0]) / span[0]  # 0 (right) -> 1 (left)
    ny = (verts[:, 1] - vmin[1]) / span[1]  # 0 (neck base) -> 1 (crown top)
    nz = (verts[:, 2] - vmin[2]) / span[2]  # 0 (back occiput) -> 1 (nose tip)

    zones = np.zeros(len(verts), dtype=np.int32)

    # Use FLAME's true anatomical scalp mask when vertex count matches (5,023 vertices)
    scalp_mask = np.zeros(len(verts), dtype=bool)
    ear_mask_pkl = np.zeros(len(verts), dtype=bool)
    if os.path.exists(MASKS_PATH) and len(verts) == 5023:
        with open(MASKS_PATH, "rb") as f:
            masks = pickle.load(f, encoding="latin1")
        scalp_mask[np.asarray(masks["scalp"], dtype=np.int64)] = True
        if "left_ear" in masks:
            ear_mask_pkl[np.asarray(masks["left_ear"], dtype=np.int64)] = True
        if "right_ear" in masks:
            ear_mask_pkl[np.asarray(masks["right_ear"], dtype=np.int64)] = True
    else:
        scalp_mask = (ny > 0.36) & (nz < 0.72)

    # Strictly bound hair-bearing regions:
    # - Sides (in front of ears, nz >= 0.42) stop at sideburn/temple level (ny >= 0.50) so nothing grows under the ears
    # - Rear (behind ears, nz < 0.42) extends down to the occipital nape hairline (ny >= 0.36)
    in_top_or_sides = scalp_mask & (nz >= 0.42) & (ny >= 0.50) & (nz < 0.76)
    in_back_or_nape = scalp_mask & (nz < 0.42) & (ny >= 0.36)
    in_hair_envelope = in_top_or_sides | in_back_or_nape

    # Assign the 5 active cutting zones
    zones[in_hair_envelope & (ny >= 0.74)] = 1                                       # 1: TOP
    zones[in_top_or_sides & (ny < 0.74) & (nx >= 0.5)] = 2                           # 2: LEFT
    zones[in_top_or_sides & (ny < 0.74) & (nx < 0.5)] = 3                            # 3: RIGHT
    zones[in_back_or_nape & (ny < 0.74) & (ny >= 0.46)] = 4                          # 4: BACK
    zones[in_back_or_nape & (ny < 0.46) & (nz < 0.34)] = 5                           # 5: NAPE (strictly posterior)

    # Ear Guard exclusion zone around both ears (never generates hair or allows cutting)
    left_ear_center = np.array([vmin[0] + 0.88 * span[0], vmin[1] + 0.48 * span[1], vmin[2] + 0.46 * span[2]])
    right_ear_center = np.array([vmin[0] + 0.12 * span[0], vmin[1] + 0.48 * span[1], vmin[2] + 0.46 * span[2]])
    dist_l_ear = np.linalg.norm(verts - left_ear_center, axis=1)
    dist_r_ear = np.linalg.norm(verts - right_ear_center, axis=1)
    ear_proximity = (dist_l_ear < 34.0) | (dist_r_ear < 34.0) | ear_mask_pkl
    zones[ear_proximity & (ny < 0.62)] = 6                                           # 6: EAR_GUARD

    # Sample 9,500 dense follicles strictly inside cuttable scalp triangles (zones 1..5)
    rng = np.random.default_rng(42)
    face_zones = zones[faces]
    cuttable_face_mask = np.all((face_zones >= 1) & (face_zones <= 5), axis=1)
    cut_faces = faces[cuttable_face_mask]

    v0 = verts[cut_faces[:, 0]]
    v1 = verts[cut_faces[:, 1]]
    v2 = verts[cut_faces[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = tri_areas / np.sum(tri_areas)

    num_follicles = 9500
    sampled_tris = rng.choice(len(cut_faces), size=num_follicles, p=probs)
    r1 = np.sqrt(rng.random(num_follicles, dtype=np.float32))
    r2 = rng.random(num_follicles, dtype=np.float32)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2

    f_sel = cut_faces[sampled_tris]
    hair_roots = (
        w0[:, None] * verts[f_sel[:, 0]] +
        w1[:, None] * verts[f_sel[:, 1]] +
        w2[:, None] * verts[f_sel[:, 2]]
    )
    hair_normals = (
        w0[:, None] * normals[f_sel[:, 0]] +
        w1[:, None] * normals[f_sel[:, 1]] +
        w2[:, None] * normals[f_sel[:, 2]]
    )
    norms = np.linalg.norm(hair_normals, axis=1, keepdims=True)
    hair_normals = hair_normals / np.maximum(norms, 1e-6)
    hair_zones = zones[f_sel[:, 0]]

    payload = {
        "vertices": np.round(verts, 2).ravel().tolist(),
        "faces": faces.ravel().tolist(),
        "zones": zones.tolist(),
        "hair_roots": np.round(hair_roots, 2).ravel().tolist(),
        "hair_normals": np.round(hair_normals, 3).ravel().tolist(),
        "hair_zones": hair_zones.tolist(),
    }
    return json.dumps(payload)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ME416 Flowbee Telescoping Shroud & Linear Actuator Simulator</title>
  <style>
    * { box-sizing: border-box; font-family: 'Segoe UI', Roboto, sans-serif; }
    body { margin: 0; overflow: hidden; background: #12151c; color: #eef2f7; display: flex; height: 100vh; }
    #sidebar {
      width: 355px; background: #1a1f2b; padding: 16px; overflow-y: auto;
      border-right: 1px solid #2c3446; display: flex; flex-direction: column; gap: 11px; z-index: 10;
    }
    h1 { font-size: 16px; margin: 0 0 4px 0; color: #60a5fa; }
    .sub { font-size: 12px; color: #94a3b8; line-height: 1.4; }
    .card {
      background: #232938; border: 1px solid #323c52; border-radius: 8px; padding: 11px;
    }
    .card h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; margin: 0 0 8px 0; color: #cbd5e1; }
    .zone-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 7px; font-size: 12.5px; }
    .zone-label { display: flex; align-items: center; gap: 7px; font-weight: 600; }
    .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
    input[type="range"] { width: 115px; accent-color: #3b82f6; }
    .val-tag { width: 52px; text-align: right; font-variant-numeric: tabular-nums; color: #93c5fd; font-weight: 600; }
    .telemetry-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; font-size: 12px; }
    .tele-box { background: #161b26; padding: 7px 9px; border-radius: 6px; border: 1px solid #2b3345; }
    .tele-title { color: #94a3b8; font-size: 10.5px; }
    .tele-val { font-size: 13.5px; font-weight: 700; margin-top: 2px; }
    .btn-row { display: flex; gap: 7px; flex-wrap: wrap; }
    button {
      flex: 1; padding: 8px 9px; border: none; border-radius: 6px; font-weight: 600;
      cursor: pointer; font-size: 12px; transition: 0.15s;
    }
    .btn-mode-cut {
      width: 100%; padding: 11px; font-size: 13px; background: #10b981; color: #06281e;
      border: 2px solid #34d399; border-radius: 7px; font-weight: 700;
    }
    .btn-mode-cut:hover { background: #34d399; }
    .btn-mode-orbit {
      width: 100%; padding: 11px; font-size: 13px; background: #3b82f6; color: #ffffff;
      border: 2px solid #93c5fd; border-radius: 7px; font-weight: 700;
    }
    .btn-mode-orbit:hover { background: #2563eb; }
    .btn-primary { background: #2563eb; color: white; }
    .btn-primary:hover { background: #1d4ed8; }
    .btn-danger { background: #dc2626; color: white; }
    .btn-danger:hover { background: #b91c1c; }
    .btn-secondary { background: #334155; color: #e2e8f0; }
    .btn-secondary:hover { background: #475569; }
    .toggle-row { display: flex; align-items: center; justify-content: space-between; font-size: 12px; margin-top: 6px; }
    #viewport { flex: 1; position: relative; cursor: crosshair; }
    #viewport.orbit-mode { cursor: grab; }
    #viewport.dragging { cursor: grabbing; }
    #hud {
      position: absolute; top: 14px; left: 14px; background: rgba(18, 21, 28, 0.90);
      border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; pointer-events: none;
      font-size: 12px; line-height: 1.55; max-width: 420px;
    }
    .badge-safe { color: #34d399; font-weight: 700; }
    .badge-stop { color: #f87171; font-weight: 700; }
    .badge-move { color: #fbbf24; font-weight: 700; }
  </style>
</head>
<body>
  <div id="sidebar">
    <div>
      <h1>ME416 Flowbee Actuator Simulator</h1>
      <div class="sub">7-stage rectangular telescoping shroud + side 12V linear actuator (30 mm/s) with real-time zone length trimming.</div>
    </div>

    <div class="card" style="padding:10px;">
      <h2 style="margin-bottom:6px;">Trackpad / Mouse Mode</h2>
      <button id="btn-mode-toggle" class="btn-mode-cut">Mode: DRAG CLIPPER (Click to Rotate)</button>
      <div style="font-size:11px; color:#94a3b8; margin-top:5px; text-align:center;">
        Tip: Press <b>Spacebar</b> anytime to swap modes
      </div>
    </div>

    <div class="card">
      <h2>Actuator &amp; Shroud Telemetry</h2>
      <div class="telemetry-grid">
        <div class="tele-box">
          <div class="tele-title">DETECTED ZONE</div>
          <div class="tele-val" id="tele-zone">TOP</div>
        </div>
        <div class="tele-box">
          <div class="tele-title">CUTTER &amp; SHROUD</div>
          <div class="tele-val badge-safe" id="tele-state">BLADE ACTIVE</div>
        </div>
        <div class="tele-box">
          <div class="tele-title">ACTUATOR STROKE</div>
          <div class="tele-val" id="tele-ext">31.8 mm (1.25")</div>
        </div>
        <div class="tele-box">
          <div class="tele-title">HAIRS TRIMMED</div>
          <div class="tele-val" id="tele-count">0 / 9500</div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Zone Cut Lengths (Inches)</h2>
      <div class="zone-row">
        <span class="zone-label"><span class="swatch" style="background:#eab308"></span>TOP</span>
        <input type="range" id="len-1" min="0.25" max="2.50" step="0.05" value="1.25">
        <span class="val-tag" id="val-1">1.25"</span>
      </div>
      <div class="zone-row">
        <span class="zone-label"><span class="swatch" style="background:#22c55e"></span>LEFT</span>
        <input type="range" id="len-2" min="0.15" max="2.00" step="0.05" value="0.50">
        <span class="val-tag" id="val-2">0.50"</span>
      </div>
      <div class="zone-row">
        <span class="zone-label"><span class="swatch" style="background:#3b82f6"></span>RIGHT</span>
        <input type="range" id="len-3" min="0.15" max="2.00" step="0.05" value="0.50">
        <span class="val-tag" id="val-3">0.50"</span>
      </div>
      <div class="zone-row">
        <span class="zone-label"><span class="swatch" style="background:#a855f7"></span>BACK</span>
        <input type="range" id="len-4" min="0.15" max="2.00" step="0.05" value="0.50">
        <span class="val-tag" id="val-4">0.50"</span>
      </div>
      <div class="zone-row">
        <span class="zone-label"><span class="swatch" style="background:#ef4444"></span>NAPE</span>
        <input type="range" id="len-5" min="0.10" max="1.25" step="0.05" value="0.25">
        <span class="val-tag" id="val-5">0.25"</span>
      </div>
      <div class="zone-row" style="margin-bottom:0; color:#94a3b8;">
        <span class="zone-label"><span class="swatch" style="background:#f8fafc"></span>EAR / NO_CUT</span>
        <span style="font-size:11px; font-weight:700; color:#f87171;">BLADE OFF (LOCKED)</span>
      </div>
    </div>

    <div class="card">
      <h2>Hardware &amp; View Settings</h2>
      <div class="zone-row">
        <span>Starting Hair Length</span>
        <input type="range" id="init-hair" min="1.20" max="3.20" step="0.10" value="2.20">
        <span class="val-tag" id="val-init-hair">2.20"</span>
      </div>
      <div class="toggle-row">
        <label for="toggle-speed">Realistic 30 mm/s Actuator Speed</label>
        <input type="checkbox" id="toggle-speed" checked>
      </div>
      <div class="toggle-row">
        <label for="toggle-zones">Show Zone Colors on Skull</label>
        <input type="checkbox" id="toggle-zones" checked>
      </div>
      <div class="toggle-row">
        <label for="toggle-vacuum">Flowbee Suction Lift</label>
        <input type="checkbox" id="toggle-vacuum" checked>
      </div>
      <div class="btn-row" style="margin-top:10px;">
        <button class="btn-primary" id="btn-auto">Auto-Demo Pass</button>
        <button class="btn-danger" id="btn-reset">Reset Hair</button>
      </div>
      <div class="btn-row" style="margin-top:7px;">
        <button class="btn-secondary" data-view="front">Front</button>
        <button class="btn-secondary" data-view="left">Left</button>
        <button class="btn-secondary" data-view="right">Right</button>
        <button class="btn-secondary" data-view="back">Back</button>
      </div>
    </div>
  </div>

  <div id="viewport">
    <div id="hud">
      <b>Active Mode:</b> <span id="hud-mode" class="badge-safe">DRAG CLIPPER (Click &amp; drag across head to cut)</span><br/>
      • Use the top sidebar button (or <b>Spacebar</b>) to switch between <b>Drag Clipper</b> and <b>Rotate Camera</b><br/>
      • <b>Scroll / Pinch:</b> Zoom In &amp; Out
    </div>
  </div>

  <script type="importmap">
    {
      "imports": {
        "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
        "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
      }
    }
  </script>

  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

    const HEAD_DATA = __HEAD_DATA_JSON__;

    const ZONE_NAMES = ["NO_CUT", "TOP", "LEFT", "RIGHT", "BACK", "NAPE", "EAR_GUARD"];
    const ZONE_COLORS = [
      new THREE.Color(0x475569), // 0: NO_CUT
      new THREE.Color(0xeab308), // 1: TOP
      new THREE.Color(0x22c55e), // 2: LEFT
      new THREE.Color(0x3b82f6), // 3: RIGHT
      new THREE.Color(0xa855f7), // 4: BACK
      new THREE.Color(0xef4444), // 5: NAPE
      new THREE.Color(0xf8fafc), // 6: EAR_GUARD
    ];
    const SKIN_COLOR = new THREE.Color(0xd6a384);

    const container = document.getElementById('viewport');
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x12151c);

    const camera = new THREE.PerspectiveCamera(42, container.clientWidth / container.clientHeight, 1, 2000);
    camera.position.set(240, 75, 275);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0, 0);

    let interactionMode = 'clipper';
    const modeBtn = document.getElementById('btn-mode-toggle');
    const hudMode = document.getElementById('hud-mode');

    function setInteractionMode(mode) {
      interactionMode = mode;
      if (mode === 'clipper') {
        controls.mouseButtons = {
          LEFT: null,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.ROTATE
        };
        modeBtn.textContent = "Mode: DRAG CLIPPER (Click to Rotate)";
        modeBtn.className = "btn-mode-cut";
        hudMode.textContent = "DRAG CLIPPER (Click & drag across head to cut)";
        hudMode.className = "badge-safe";
        container.classList.remove('orbit-mode');
      } else {
        controls.mouseButtons = {
          LEFT: THREE.MOUSE.ROTATE,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.PAN
        };
        modeBtn.textContent = "Mode: ROTATE CAMERA (Click to Cut)";
        modeBtn.className = "btn-mode-orbit";
        hudMode.textContent = "ROTATE CAMERA (Click & drag to orbit around head)";
        hudMode.className = "badge-move";
        container.classList.add('orbit-mode');
      }
    }

    modeBtn.addEventListener('click', () => {
      setInteractionMode(interactionMode === 'clipper' ? 'orbit' : 'clipper');
    });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && document.activeElement.tagName !== 'BUTTON') {
        e.preventDefault();
        setInteractionMode(interactionMode === 'clipper' ? 'orbit' : 'clipper');
      }
    });

    setInteractionMode('clipper');

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.15);
    dirLight.position.set(180, 260, 220);
    scene.add(dirLight);
    const backLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
    backLight.position.set(-180, 120, -220);
    scene.add(backLight);

    // Build Skull Mesh
    const skullGeo = new THREE.BufferGeometry();
    const verts = new Float32Array(HEAD_DATA.vertices);
    const faces = new Uint32Array(HEAD_DATA.faces);
    skullGeo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    skullGeo.setIndex(new THREE.BufferAttribute(faces, 1));
    skullGeo.computeVertexNormals();

    const colorArr = new Float32Array(verts.length);
    function updateSkullColors(showZones) {
      for (let i = 0; i < HEAD_DATA.zones.length; i++) {
        const c = showZones ? ZONE_COLORS[HEAD_DATA.zones[i]] : SKIN_COLOR;
        colorArr[i * 3] = c.r;
        colorArr[i * 3 + 1] = c.g;
        colorArr[i * 3 + 2] = c.b;
      }
      skullGeo.setAttribute('color', new THREE.BufferAttribute(colorArr, 3));
      skullGeo.attributes.color.needsUpdate = true;
    }
    updateSkullColors(true);

    const skullMesh = new THREE.Mesh(skullGeo, new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.65, metalness: 0.05
    }));
    scene.add(skullMesh);

    // Dense 9,500-strand 2-segment volumetric hair system
    const numHairs = HEAD_DATA.hair_zones.length;
    const roots = new Float32Array(HEAD_DATA.hair_roots);
    const hNormals = new Float32Array(HEAD_DATA.hair_normals);
    const hairLengthsInches = new Float32Array(numHairs);
    const hairTrimmed = new Uint8Array(numHairs);

    const hairPositions = new Float32Array(numHairs * 12);
    const hairColors = new Float32Array(numHairs * 12);
    const hairGeo = new THREE.BufferGeometry();
    hairGeo.setAttribute('position', new THREE.BufferAttribute(hairPositions, 3));
    hairGeo.setAttribute('color', new THREE.BufferAttribute(hairColors, 3));

    const hairLines = new THREE.LineSegments(hairGeo, new THREE.LineBasicMaterial({ vertexColors: true }));
    scene.add(hairLines);

    let clipperPos = new THREE.Vector3(0, 95, 20);
    let clipperNormal = new THREE.Vector3(0, 1, 0.2).normalize();
    let currentStrokeMm = 31.75;
    let targetStrokeMm = 31.75;
    let currentDetectedZone = 1;

    function resetAllHair() {
      const initLen = parseFloat(document.getElementById('init-hair').value);
      hairTrimmed.fill(0);
      for (let i = 0; i < numHairs; i++) {
        hairLengthsInches[i] = initLen;
      }
      updateHairGeometry();
      updateTelemetry(currentDetectedZone);
    }

    function updateHairGeometry() {
      const vacuumOn = document.getElementById('toggle-vacuum').checked;
      for (let i = 0; i < numHairs; i++) {
        const rx = roots[i * 3];
        const ry = roots[i * 3 + 1];
        const rz = roots[i * 3 + 2];

        const nx = hNormals[i * 3];
        const ny = hNormals[i * 3 + 1];
        const nz = hNormals[i * 3 + 2];

        const lenMm = hairLengthsInches[i] * 25.4;

        const dx = rx - clipperPos.x;
        const dy = ry - clipperPos.y;
        const dz = rz - clipperPos.z;
        const distToNozzle = Math.sqrt(dx * dx + dy * dy + dz * dz);

        const suctionPull = (vacuumOn && distToNozzle < 48.0) ? (1.0 - distToNozzle / 48.0) : 0.0;
        const lengthFactor = Math.min(lenMm / 50.0, 1.2);
        const droopMid = 0.22 * lengthFactor * (1.0 - suctionPull);
        const droopTip = 0.48 * lengthFactor * (1.0 - suctionPull);

        let mx = nx, my = ny - droopMid, mz = nz;
        const mMag = Math.sqrt(mx * mx + my * my + mz * mz) || 1.0;
        mx /= mMag; my /= mMag; mz /= mMag;

        const midX = rx + mx * (lenMm * 0.52);
        const midY = ry + my * (lenMm * 0.52);
        const midZ = rz + mz * (lenMm * 0.52);

        let tx = nx, ty = ny - droopTip, tz = nz;
        const tMag = Math.sqrt(tx * tx + ty * ty + tz * tz) || 1.0;
        tx /= tMag; ty /= tMag; tz /= tMag;

        const tipX = midX + tx * (lenMm * 0.48);
        const tipY = midY + ty * (lenMm * 0.48);
        const tipZ = midZ + tz * (lenMm * 0.48);

        const baseIdx = i * 12;
        hairPositions[baseIdx]     = rx;
        hairPositions[baseIdx + 1] = ry;
        hairPositions[baseIdx + 2] = rz;
        hairPositions[baseIdx + 3] = midX;
        hairPositions[baseIdx + 4] = midY;
        hairPositions[baseIdx + 5] = midZ;

        hairPositions[baseIdx + 6]  = midX;
        hairPositions[baseIdx + 7]  = midY;
        hairPositions[baseIdx + 8]  = midZ;
        hairPositions[baseIdx + 9]  = tipX;
        hairPositions[baseIdx + 10] = tipY;
        hairPositions[baseIdx + 11] = tipZ;

        const isTrimmed = hairTrimmed[i] === 1;
        const rootR = 0.14, rootG = 0.10, rootB = 0.08;
        const tipR  = suctionPull > 0.25 ? 0.65 : (isTrimmed ? 0.46 : 0.34);
        const tipG  = suctionPull > 0.25 ? 0.55 : (isTrimmed ? 0.36 : 0.25);
        const tipB  = suctionPull > 0.25 ? 0.38 : (isTrimmed ? 0.24 : 0.17);

        const midR = 0.5 * (rootR + tipR);
        const midG = 0.5 * (rootG + tipG);
        const midB = 0.5 * (rootB + tipB);

        hairColors[baseIdx]     = rootR; hairColors[baseIdx + 1] = rootG; hairColors[baseIdx + 2] = rootB;
        hairColors[baseIdx + 3] = midR;  hairColors[baseIdx + 4] = midG;  hairColors[baseIdx + 5] = midB;
        hairColors[baseIdx + 6] = midR;  hairColors[baseIdx + 7] = midG;  hairColors[baseIdx + 8] = midB;
        hairColors[baseIdx + 9] = tipR;  hairColors[baseIdx + 10] = tipG; hairColors[baseIdx + 11] = tipB;
      }
      hairGeo.attributes.position.needsUpdate = true;
      hairGeo.attributes.color.needsUpdate = true;
    }

    // Build 7-stage telescoping Flowbee attachment + side linear actuator
    const endEffector = new THREE.Group();

    const matGreyStage = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.45, metalness: 0.25 });
    const matDarkRim   = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.4, metalness: 0.35 });
    const matRedBase   = new THREE.MeshStandardMaterial({ color: 0x991b1b, roughness: 0.45, metalness: 0.2 });
    const matActuator  = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.6 });
    const matChromeRod = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.15, metalness: 0.9 });
    const matBlade     = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.25, metalness: 0.85 });

    function createRectangularTube(outerW, outerD, wall, height, mat) {
      const shape = new THREE.Shape();
      shape.moveTo(-outerW / 2, -outerD / 2);
      shape.lineTo( outerW / 2, -outerD / 2);
      shape.lineTo( outerW / 2,  outerD / 2);
      shape.lineTo(-outerW / 2,  outerD / 2);
      shape.closePath();

      const hole = new THREE.Path();
      const iw = outerW - 2 * wall;
      const id = outerD - 2 * wall;
      hole.moveTo(-iw / 2, -id / 2);
      hole.lineTo( iw / 2, -id / 2);
      hole.lineTo( iw / 2,  id / 2);
      hole.lineTo(-iw / 2,  id / 2);
      hole.closePath();
      shape.holes.push(hole);

      const geo = new THREE.ExtrudeGeometry(shape, { depth: height, bevelEnabled: false });
      geo.rotateX(-Math.PI / 2);
      return new THREE.Mesh(geo, mat);
    }

    const NUM_STAGES = 7;
    const stageMeshes = [];
    const baseOuterW = 54.0;
    const baseOuterD = 26.0;
    const wallT = 1.35;

    for (let s = 0; s < NUM_STAGES; s++) {
      const w = baseOuterW - s * 2.9;
      const d = baseOuterD - s * 2.5;
      const h = 11.0;
      const m = createRectangularTube(w, d, wallT, h, s === 0 ? matDarkRim : matGreyStage);
      endEffector.add(m);
      stageMeshes.push(m);
    }

    const flangeLip = createRectangularTube(baseOuterW + 4.0, baseOuterD + 4.0, 2.5, 2.0, matDarkRim);
    endEffector.add(flangeLip);

    const clevisZ = baseOuterD / 2 + 4.5;
    const earGeo = new THREE.BoxGeometry(2.4, 9.0, 7.5);
    const clevisEarL = new THREE.Mesh(earGeo, matDarkRim);
    clevisEarL.position.set(-4.2, 4.5, clevisZ);
    const clevisEarR = new THREE.Mesh(earGeo, matDarkRim);
    clevisEarR.position.set( 4.2, 4.5, clevisZ);
    const clevisPin = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.6, 12.5, 14), matChromeRod);
    clevisPin.rotation.z = Math.PI / 2;
    clevisPin.position.set(0, 6.2, clevisZ + 1.2);
    endEffector.add(clevisEarL, clevisEarR, clevisPin);

    const movingFlowbeeGroup = new THREE.Group();
    const redW = baseOuterW - NUM_STAGES * 2.9;
    const redD = baseOuterD - NUM_STAGES * 2.5;
    const redAdapter = createRectangularTube(redW, redD, 1.6, 14.0, matRedBase);
    movingFlowbeeGroup.add(redAdapter);

    const bladeBar1 = new THREE.Mesh(new THREE.BoxGeometry(redW - 3.5, 1.2, 2.2), matBlade);
    bladeBar1.position.set(0, 1.2, -2.2);
    const bladeBar2 = new THREE.Mesh(new THREE.BoxGeometry(redW - 3.5, 1.2, 2.2), matBlade);
    bladeBar2.position.set(0, 1.2,  2.2);
    movingFlowbeeGroup.add(bladeBar1, bladeBar2);

    const collarClamp = new THREE.Mesh(new THREE.BoxGeometry(redW + 5.0, 7.0, redD + 5.0), matActuator);
    collarClamp.position.set(0, 15.5, 0);
    movingFlowbeeGroup.add(collarClamp);

    const sideArm = new THREE.Mesh(new THREE.BoxGeometry(16.0, 7.0, 15.0), matActuator);
    sideArm.position.set(0, 15.5, (redD + 5.0) / 2 + 5.5);
    movingFlowbeeGroup.add(sideArm);

    const vacuumHose = new THREE.Mesh(
      new THREE.CylinderGeometry(12.5, 13.5, 36.0, 24),
      new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.7 })
    );
    vacuumHose.position.set(0, 36.0, 0);
    movingFlowbeeGroup.add(vacuumHose);

    const actuatorBody = new THREE.Mesh(new THREE.BoxGeometry(11.5, 44.0, 11.5), matActuator);
    actuatorBody.position.set(0, 34.0, clevisZ + 1.2);
    movingFlowbeeGroup.add(actuatorBody);

    endEffector.add(movingFlowbeeGroup);

    const actuatorRod = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.4, 1.0, 14), matChromeRod);
    endEffector.add(actuatorRod);

    const statusHalo = new THREE.Mesh(
      new THREE.RingGeometry(27.0, 29.0, 32),
      new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide })
    );
    statusHalo.rotation.x = -Math.PI / 2;
    statusHalo.position.y = 0.4;
    endEffector.add(statusHalo);

    scene.add(endEffector);

    function updateTelescopingKinematics(strokeMm) {
      const clampedStroke = Math.max(0.0, Math.min(72.0, strokeMm));
      const perStageShift = clampedStroke / (NUM_STAGES - 1);
      for (let s = 0; s < NUM_STAGES; s++) {
        stageMeshes[s].position.y = s * perStageShift;
      }
      movingFlowbeeGroup.position.y = clampedStroke;

      const rodBottomY = 6.2;
      const rodTopY = clampedStroke + 16.0;
      const rodLen = Math.max(2.0, rodTopY - rodBottomY);
      actuatorRod.scale.set(1, rodLen, 1);
      actuatorRod.position.set(0, rodBottomY + rodLen / 2, clevisZ + 1.2);
    }

    function getTargetLengthInches(zoneId) {
      if (zoneId >= 1 && zoneId <= 5) {
        return parseFloat(document.getElementById(`len-${zoneId}`).value);
      }
      return 0.0;
    }

    function updateTelemetry(zoneId) {
      const zName = ZONE_NAMES[zoneId] || "NO_CUT";
      const teleZone = document.getElementById('tele-zone');
      const teleState = document.getElementById('tele-state');
      const teleExt = document.getElementById('tele-ext');
      const teleCount = document.getElementById('tele-count');

      teleZone.textContent = zName;
      teleZone.style.color = '#' + ZONE_COLORS[zoneId].getHexString();

      const curInches = currentStrokeMm / 25.4;
      teleExt.textContent = `${currentStrokeMm.toFixed(1)} mm (${curInches.toFixed(2)}")`;

      if (zoneId >= 1 && zoneId <= 5) {
        const isMoving = Math.abs(targetStrokeMm - currentStrokeMm) > 1.0;
        teleState.textContent = isMoving ? "ACTUATING STROKE..." : "BLADE ACTIVE";
        teleState.className = isMoving ? "tele-val badge-move" : "tele-val badge-safe";
        statusHalo.material.color.setHex(0x34d399);
        matBlade.emissive.setHex(0x0284c7);
      } else {
        teleState.textContent = "NO-CUT LOCKOUT";
        teleState.className = "tele-val badge-stop";
        statusHalo.material.color.setHex(0xef4444);
        matBlade.emissive.setHex(0x000000);
      }

      let trimmedCount = 0;
      for (let i = 0; i < numHairs; i++) trimmedCount += hairTrimmed[i];
      teleCount.textContent = `${trimmedCount} / ${numHairs}`;
    }

    function performCutAtCurrentPosition() {
      if (currentDetectedZone < 1 || currentDetectedZone > 5) return;
      const activeBladeHeightInches = Math.max(
        getTargetLengthInches(currentDetectedZone),
        currentStrokeMm / 25.4
      );
      const cutRadiusSq = 25.0 * 25.0;
      let didCut = false;

      for (let i = 0; i < numHairs; i++) {
        const hz = HEAD_DATA.hair_zones[i];
        if (hz < 1 || hz > 5) continue;
        const dx = roots[i * 3] - clipperPos.x;
        const dy = roots[i * 3 + 1] - clipperPos.y;
        const dz = roots[i * 3 + 2] - clipperPos.z;
        if (dx * dx + dy * dy + dz * dz <= cutRadiusSq) {
          const safeLen = Math.max(getTargetLengthInches(hz), activeBladeHeightInches);
          if (hairLengthsInches[i] > safeLen + 0.01) {
            hairLengthsInches[i] = safeLen;
            hairTrimmed[i] = 1;
            didCut = true;
          }
        }
      }
      if (didCut) updateHairGeometry();
    }

    function moveClipperToSurface(hitPoint, faceNormal) {
      clipperPos.copy(hitPoint);
      clipperNormal.copy(faceNormal).normalize();

      endEffector.position.copy(clipperPos);
      endEffector.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), clipperNormal);

      let bestDistSq = Infinity;
      let detectedZone = 0;
      for (let i = 0; i < HEAD_DATA.zones.length; i++) {
        const dx = verts[i * 3] - hitPoint.x;
        const dy = verts[i * 3 + 1] - hitPoint.y;
        const dz = verts[i * 3 + 2] - hitPoint.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          detectedZone = HEAD_DATA.zones[i];
        }
      }

      currentDetectedZone = detectedZone;
      if (detectedZone >= 1 && detectedZone <= 5) {
        targetStrokeMm = getTargetLengthInches(detectedZone) * 25.4;
      } else {
        targetStrokeMm = 68.0;
      }

      if (!document.getElementById('toggle-speed').checked) {
        currentStrokeMm = targetStrokeMm;
        updateTelescopingKinematics(currentStrokeMm);
      }

      performCutAtCurrentPosition();
      updateHairGeometry();
      updateTelemetry(currentDetectedZone);
    }

    // Raycasting for Dragging Clipper Across the Head (only active in 'clipper' mode)
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let isDraggingClipper = false;

    function raycastHead(clientX, clientY) {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(skullMesh);
      if (hits.length > 0) {
        const hit = hits[0];
        const worldNormal = hit.face.normal.clone().transformDirection(skullMesh.matrixWorld);
        moveClipperToSurface(hit.point, worldNormal);
        return true;
      }
      return false;
    }

    renderer.domElement.addEventListener('pointerdown', (e) => {
      if (interactionMode === 'clipper' && e.button === 0) {
        isDraggingClipper = true;
        container.classList.add('dragging');
        raycastHead(e.clientX, e.clientY);
      } else if (interactionMode === 'orbit' && e.button === 0) {
        container.classList.add('dragging');
      }
    });

    window.addEventListener('pointermove', (e) => {
      if (interactionMode === 'clipper' && isDraggingClipper) {
        raycastHead(e.clientX, e.clientY);
      }
    });

    window.addEventListener('pointerup', () => {
      isDraggingClipper = false;
      container.classList.remove('dragging');
    });

    // UI Controls
    for (let z = 1; z <= 5; z++) {
      const slider = document.getElementById(`len-${z}`);
      const label = document.getElementById(`val-${z}`);
      slider.addEventListener('input', () => {
        label.textContent = `${parseFloat(slider.value).toFixed(2)}"`;
        if (currentDetectedZone === z) {
          targetStrokeMm = parseFloat(slider.value) * 25.4;
        }
      });
    }

    document.getElementById('init-hair').addEventListener('input', (e) => {
      document.getElementById('val-init-hair').textContent = `${parseFloat(e.target.value).toFixed(2)}"`;
      resetAllHair();
    });

    document.getElementById('toggle-zones').addEventListener('change', (e) => {
      updateSkullColors(e.target.checked);
    });

    document.getElementById('toggle-vacuum').addEventListener('change', updateHairGeometry);
    document.getElementById('btn-reset').addEventListener('click', resetAllHair);

    const VIEW_PRESETS = {
      front: [0, 30, 340],
      left:  [340, 30, 0],
      right: [-340, 30, 0],
      back:  [0, 30, -340],
    };
    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const [x, y, z] = VIEW_PRESETS[btn.dataset.view];
        camera.position.set(x, y, z);
        controls.target.set(0, 0, 0);
      });
    });

    // Auto-Demo Sweep
    let demoRunning = false;
    document.getElementById('btn-auto').addEventListener('click', () => {
      if (demoRunning) return;
      demoRunning = true;
      let t = 0;
      const timer = setInterval(() => {
        t += 0.03;
        const angle = t * 2.0;
        const height = 95 * Math.cos(t * 0.65);
        const dir = new THREE.Vector3(Math.sin(angle) * 140, height + 20, Math.cos(angle) * 140).normalize();
        raycaster.set(dir.clone().multiplyScalar(280), dir.clone().negate());
        const hits = raycaster.intersectObject(skullMesh);
        if (hits.length > 0) {
          moveClipperToSurface(hits[0].point, hits[0].face.normal);
        }
        if (t > Math.PI * 2.4) {
          clearInterval(timer);
          demoRunning = false;
        }
      }, 25);
    });

    window.addEventListener('resize', () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });

    let lastTime = performance.now();
    resetAllHair();
    updateTelescopingKinematics(currentStrokeMm);
    moveClipperToSurface(new THREE.Vector3(0, 95, 20), new THREE.Vector3(0, 1, 0.2));

    function animate(now) {
      requestAnimationFrame(animate);
      const dt = Math.min((now - lastTime) / 1000.0, 0.1);
      lastTime = now;

      const realisticSpeed = document.getElementById('toggle-speed').checked;
      if (Math.abs(targetStrokeMm - currentStrokeMm) > 0.1) {
        if (realisticSpeed) {
          const maxStep = 30.0 * dt;
          const diff = targetStrokeMm - currentStrokeMm;
          currentStrokeMm += Math.sign(diff) * Math.min(Math.abs(diff), maxStep);
        } else {
          currentStrokeMm = targetStrokeMm;
        }
        updateTelescopingKinematics(currentStrokeMm);
        performCutAtCurrentPosition();
        updateTelemetry(currentDetectedZone);
      }

      controls.update();
      renderer.render(scene, camera);
    }
    animate(performance.now());
  </script>
</body>
</html>
"""


def main():
    print("Loading skull mesh & initializing 7-stage telescoping Flowbee simulator...")
    head_json = build_head_and_zones_json()
    html_page = HTML_TEMPLATE.replace("__HEAD_DATA_JSON__", head_json)

    class SimHandler(SimpleHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html_page.encode("utf-8"))

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", PORT), SimHandler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Simulator running at {url} — opening in your browser...")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nSimulator stopped.")
        server.server_close()


if __name__ == "__main__":
    main()