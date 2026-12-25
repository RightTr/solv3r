"""Saving reconstructions: cameras and depth as .npz, coloured point clouds as .ply and as a browser viewer (.html)."""
import base64
import json
import os

import numpy as np
import torch


def write_ply(path, xyz, rgb):
    """xyz (N, 3) float, rgb (N, 3) uint8 -> binary little-endian PLY."""
    xyz, rgb = np.asarray(xyz, np.float32), np.asarray(rgb, np.uint8)
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rec["p"], rec["c"] = xyz, rgb
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(rec.tobytes())


_VIEWER = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>__TITLE__</title>
<style>html,body{margin:0;height:100%;overflow:hidden;background:#0b0d10;color:#d9dde2;font:13px system-ui,sans-serif}
#info,#ui{position:absolute;background:#09131ee6;padding:10px 14px;border-radius:9px;left:14px}
#info{bottom:14px;pointer-events:none}#ui{top:14px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
#ui label{display:flex;align-items:center;gap:6px}input{accent-color:#45d7be}
button{cursor:pointer;background:#24384a;color:white;border:0;border-radius:5px;padding:6px 10px}</style>
</head><body><div id="info"></div>
<div id="ui"><button id="reset">Reset view</button><button id="top" hidden>Top view</button><label>Point size <input id="size" type="range" min="1" max="40" value="8"></label>
<label><input id="cams" type="checkbox" checked> Trajectory</label></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const D = __DATA__;
const raw = atob(D.points), bytes = new Uint8Array(raw.length);
for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
const q = new Uint16Array(bytes.buffer, 0, D.n * 3), pos = new Float32Array(D.n * 3);
for (let i = 0; i < D.n * 3; i++) { const k = i % 3; pos[i] = D.lo[k] + (q[i] / 65535) * (D.hi[k] - D.lo[k]); }
const geo = new THREE.BufferGeometry();
geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
geo.setAttribute("color", new THREE.BufferAttribute(new Uint8Array(bytes.buffer, D.n * 6, D.n * 3), 3, true));
const mat = new THREE.PointsMaterial({ size: 0.008, vertexColors: true, sizeAttenuation: true });
const scene = new THREE.Scene(), renderer = new THREE.WebGLRenderer();
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2)); document.body.appendChild(renderer.domElement);
scene.add(new THREE.Points(geo, mat));
const path = new THREE.Line(new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(new Float32Array(D.cams.flat()), 3)),
                            new THREE.LineBasicMaterial({ color: D.map ? 0xff468a : 0x6ea7e3 }));
scene.add(path);
if (D.map) {
  const dots = new THREE.Points(path.geometry, new THREE.PointsMaterial({size: 4, sizeAttenuation: false, color: 0xff468a}));
  path.add(dots);
}
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100), controls = new THREE.OrbitControls(camera, renderer.domElement);
function frameMap(top) {
  const eye = new THREE.Vector3(0, top ? 1 : 0.78, top ? 0.0001 : 1).normalize();
  const right = new THREE.Vector3(1,0,0), up = eye.clone().cross(right);
  const samples = [], v = new THREE.Vector3();
  for (let i = 0; i < D.n; i += Math.max(1, Math.floor(D.n / 4096)))
    samples.push(v.fromArray(pos, i * 3).clone());
  const cams = D.cams.map(c => new THREE.Vector3(...c));
  const target = controls.target.set(0,0,0);
  for (const axis of [right, up, eye]) {
    const values = samples.map(p => p.dot(axis)).sort((a,b) => a-b);
    let lo = values[Math.floor(values.length * .005)], hi = values[Math.floor(values.length * .995)];
    for (const c of cams) { lo = Math.min(lo, c.dot(axis)); hi = Math.max(hi, c.dot(axis)); }
    target.addScaledVector(axis, (lo + hi) / 2);
  }
  const distance = p => {
    v.copy(p).sub(target);
    const span = Math.max(Math.abs(v.x) * innerHeight / innerWidth, Math.abs(v.dot(up)));
    return v.dot(eye) + span * 2.75;
  };
  const depths = samples.map(distance).sort((a,b) => a-b);
  let radius = Math.max(.1, depths[Math.floor(depths.length * .995)]);
  for (const c of cams) radius = Math.max(radius, distance(c));
  camera.position.copy(target).addScaledVector(eye, radius + .04);
  controls.update();
}
if (D.map) frameMap(false);
else { camera.position.set(0, .9, 2.4); controls.update(); }
controls.saveState();
document.getElementById("reset").onclick = () => controls.reset();
const topView = document.getElementById("top");
topView.hidden = !D.map;
topView.onclick = () => frameMap(true);
const render = () => renderer.render(scene, camera);
const resize = () => { renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); render(); };
controls.addEventListener("change", render); addEventListener("resize", resize);
document.getElementById("size").oninput = (e) => { mat.size = e.target.value / 1000; render(); };
document.getElementById("cams").onchange = (e) => { path.visible = e.target.checked; render(); };
document.getElementById("info").textContent = `${D.title}: ${D.n.toLocaleString()} of ${D.total.toLocaleString()} points. Drag to rotate, scroll to zoom, right-drag to pan.`;
resize();
</script></body></html>
"""


def write_html(path, xyz, rgb, c2w=None, max_points=300000, title="Solv3R", *, map_track=None):
    """A point cloud as one self-contained .html file that opens in a browser (three.js is loaded from a CDN).
    xyz (N, 3), rgb (N, 3) uint8, c2w (S, 4, 4) the cameras: their path is drawn and they set the start view.
    map_track supplies XYZ camera centres in an east, north, up map.
    Clouds larger than max_points are subsampled."""
    xyz, rgb = np.asarray(xyz, np.float64), np.asarray(rgb, np.uint8)
    total = len(xyz)
    if total > max_points:
        idx = np.sort(np.random.default_rng(0).choice(total, max_points, replace=False))
        xyz, rgb = xyz[idx], rgb[idx]
    c = np.median(xyz, 0)
    r = max(float(np.percentile(np.linalg.norm(xyz - c, axis=1), 80)), 1e-9)
    if map_track is not None:
        R = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        centers = np.asarray(map_track, dtype=np.float64)
    else:
        centers = None if c2w is None else c2w[:, :3, 3]
        up, fwd = (np.array([0.0, -1, 0]), np.array([0.0, 0, 1])) if c2w is None else (-c2w[:, :3, 1].mean(0), c2w[:, :3, 2].mean(0))
        up = up / np.linalg.norm(up)
        fwd = fwd - (fwd @ up) * up
        fwd = fwd / np.linalg.norm(fwd) if np.linalg.norm(fwd) > 1e-6 else np.cross(up, [1.0, 0, 0])
        R = np.stack([np.cross(fwd, up), up, -fwd])                        # viewer frame: y up, the capture looks along -z
    V = (xyz - c) @ R.T / r
    keep = np.linalg.norm(V, axis=1) < 6                               # far stray points would stretch the quantization box
    V, rgb = V[keep], rgb[keep]
    if map_track is not None:
        # Frame the flight and the ground together, even for a short, high flight.
        bounds = np.vstack((np.percentile(xyz[keep], [.5, 99.5], axis=0), centers))
        c = (bounds.min(0) + bounds.max(0)) / 2
        r = max(np.linalg.norm(bounds - c, axis=1).max(), 1e-9)
        V = (xyz[keep] - c) @ R.T / r
    lo, hi = V.min(0), V.max(0)
    q = np.round((V - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2")
    cams = [] if centers is None else ((centers - c) @ R.T / r).round(4).tolist()
    data = dict(title=title, map=map_track is not None, n=len(V), total=total, lo=lo.tolist(), hi=hi.tolist(), cams=cams,
                points=base64.b64encode(q.tobytes() + np.ascontiguousarray(rgb).tobytes()).decode())
    with open(path, "w") as f:
        f.write(_VIEWER.replace("__TITLE__", title).replace("__DATA__", json.dumps(data)))


def save_solve(prefix, images, pred, names=None, keep=1.0, sky=False, html=False, view_keep=1.0):
    """Saves a decoded solve (Terra3RNetwork.decode) as <prefix>.npz (c2w, K, depth, depth_conf) and <prefix>.ply, the points the
    viewer shows (scene_points; view_keep: meta["view_keep"] of the viewer's pack). sky=True leaves the sky out.
    html=True also writes a simple viewer <prefix>.html (the examples write the demo's viewer with terra3r.viewer)."""
    from .network.cameras import cameras_from_pose_enc

    hw = tuple(pred["depth"].shape[1:3])
    c2w, K = cameras_from_pose_enc(pred["pose_enc"], hw)
    depth = pred["depth"][..., 0].float().cpu().numpy()
    conf = pred["depth_conf"].float().cpu().numpy()
    np.savez_compressed(f"{prefix}.npz", c2w=c2w.numpy(), K=K.numpy(), depth=depth.astype(np.float16),
                        depth_conf=conf.astype(np.float16), **({"names": np.array(names)} if names else {}))
    xyz, rgb = scene_points(pred["world_points"].float().cpu().numpy(), conf, depth, images, keep, sky, view_keep)
    write_ply(f"{prefix}.ply", xyz, rgb)
    if html:
        write_html(f"{prefix}.html", xyz, rgb, c2w.numpy(), title=os.path.basename(prefix))


def sky_mask(images):
    """(S, H, W) bool, True on sky, for images (S, 3, H, W) in [0, 1]: the sky segmentation network of the DVLT demo
    (onnxruntime; the model, 176 MB, is downloaded to ./skyseg.onnx on first use)."""
    from terra3r.viewer.skyseg import segment_sky

    return segment_sky(torch.as_tensor(images).float().cpu())


def scene_points(points, conf, depth, images, keep=1.0, sky=False, view_keep=1.0):
    """Points (S, H, W, 3) and their colours as the viewer shows them, at every pixel (terra3r.viewer.pack.solve_export):
    no depth edges ("flying pixels"), no sky (sky=True), no stray far points, of each view its most confident view_keep
    share (the viewer's point budget), then the scene's most confident `keep` share (its confidence filtering; 1: all).
    images (S, 3, H, W) in [0, 1], depth (S, H, W)."""
    from terra3r.viewer.pack import solve_export

    return solve_export(points, conf, depth, images, view_keep, keep, sky)
