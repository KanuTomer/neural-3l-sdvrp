"""The 3D view of one method's loaded trucks.

A shorter version of the viewer in the dissertation demo (GA-based-Truck-Loading@0d8cfa5,
truck_loading/visualization/viewer.py). New here: each stop has its own colour and an entry in a list,
split orders are marked, and a slider shows the boxes in the order the packer placed them.

The view is a separate page in an iframe. Names from an uploaded file are only ever shown as plain
text, and the iframe is sandboxed. Three.js is loaded from unpkg.com, so the view needs internet access.
"""
from __future__ import annotations

import json
from html import escape
from typing import Any

from routing3l.instances import CONTAINER
from routing3l.solve import METHODS

HEIGHT = 560

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;600&display=swap">
<style>
:root { --bg: #f7f8f6; --panel: #e9ebe8; --text: #1b2a33; --soft: #56636b; --line: #c9cec9; --edge: #1b2a33; --mark: #1b2a33; color-scheme: light dark; }
@media (prefers-color-scheme: dark) { :root { --bg: #2a3034; --panel: #1f2427; --text: #e4e8ea; --soft: #9aa6ad; --line: #3a4247; --edge: #c3ccd1; --mark: #f2b90f; } }
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { display: grid; grid-template-columns: 1fr 260px; background: var(--bg); color: var(--text); font: 15px/1.4 Barlow, system-ui, sans-serif; overflow: hidden; }
#scene { position: relative; min-width: 0; min-height: 0; touch-action: none; cursor: grab; }
#scene canvas { display: block; }
#message { position: absolute; inset: 0; display: grid; place-items: center; padding: 24px; text-align: center; color: var(--soft); }
#info { position: absolute; left: 12px; bottom: 12px; right: 12px; color: var(--soft); pointer-events: none; }
aside { display: flex; flex-direction: column; gap: 10px; padding: 12px; background: var(--panel); border-left: 1px solid var(--line); min-height: 0; }
select, button { font: inherit; color: inherit; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
select, input { width: 100%; }
#stops { list-style: none; margin: 0; padding: 0; overflow-y: auto; flex: 1; }
#stops button { display: flex; gap: 8px; align-items: baseline; width: 100%; text-align: left; border: 0; background: none; padding: 4px; }
#stops button[aria-pressed=true] { background: var(--bg); box-shadow: inset 3px 0 var(--mark); }
button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--mark); outline-offset: 1px; }
#play { font-weight: 600; }
input[type=range] { accent-color: var(--mark); }
#stops i { flex: none; width: 12px; height: 12px; border-radius: 3px; align-self: center; }
#stops small { color: var(--soft); }
@media (max-width: 640px) { body { grid-template-columns: 1fr; grid-template-rows: 1fr 340px; } aside { border-left: 0; border-top: 1px solid var(--line); } }
</style></head><body>
<div id="scene"><div id="message">Loading the 3D view…</div><div id="info"></div></div>
<aside>
  <select id="truck" aria-label="Truck"></select>
  <div id="facts"></div>
  <ol id="stops"></ol>
  <label>Boxes loaded: <span id="count"></span><input id="slider" type="range" min="0"></label>
  <button id="play">Play the loading</button>
</aside>
<script type="module">
const data = __DATA__;
const $ = id => document.getElementById(id);
const M = 1 / 1000, [L, W, H] = [data.truck.L * M, data.truck.W * M, data.truck.H * M];
const hsl = (i, n) => [Math.round(360 * i / n + 205) % 360, 58, i % 2 ? 42 : 58];  // a colour for each stop
const colour = (i, n) => { const [h, s, l] = hsl(i, n); return `hsl(${h} ${s}% ${l}%)`; };
let route, meshes = [], chosen = null, timer = null, draw = () => {};

data.routes.forEach((r, i) => $('truck').add(new Option(`Truck ${i + 1} of ${data.routes.length}`, i)));

function showTruck(i) {
  stop();
  route = data.routes[i];
  chosen = null;
  $('facts').textContent = `${route.boxes.length} boxes, ${(route.fill * 100).toFixed(0)}% full, distance ${Math.round(route.distance).toLocaleString('en')}`;
  $('stops').replaceChildren(...route.stops.map((s, k) => {
    const li = document.createElement('li'), b = document.createElement('button'), dot = document.createElement('i'), text = document.createElement('span');
    dot.style.background = colour(k, route.stops.length);
    text.textContent = `${k + 1}. Customer ${s.customer} `;
    const small = document.createElement('small');
    small.textContent = s.whole_order ? `${s.boxes.length} boxes` : `part of a split order: ${s.boxes.length} of ${data.orders[s.customer]} boxes`;
    text.append(small);
    b.append(dot, text);
    b.setAttribute('aria-pressed', 'false');
    b.onclick = () => choose(chosen === s.customer ? null : s.customer);
    li.append(b);
    return li;
  }));
  $('slider').max = route.boxes.length;
  rebuild();
  show(route.boxes.length);
  choose(null);
}
function choose(customer) {
  chosen = customer;
  [...$('stops').querySelectorAll('button')].forEach((b, k) => b.setAttribute('aria-pressed', String(route.stops[k].customer === chosen)));
  for (const m of meshes) {
    const on = chosen === null || m.userData.customer === chosen;
    m.material.opacity = on ? 1 : 0.08;
    m.material.depthWrite = on;
    m.children[0].material.opacity = on ? 0.6 : 0.1;
  }
  $('info').textContent = chosen === null ? 'Drag to turn the truck. Click a box or a customer to pick out that order.' : `Customer ${chosen} is picked out. Click again to show every order.`;
  draw();
}
function show(n) {
  $('slider').value = n;
  $('count').textContent = `${n} of ${route.boxes.length}`;
  meshes.forEach((m, i) => { m.visible = i < n; });
  draw();
}
function stop() { clearInterval(timer); timer = null; $('play').textContent = 'Play the loading'; }
let rebuild = () => {};
$('truck').onchange = e => showTruck(Number(e.target.value));
$('slider').oninput = e => { stop(); show(Number(e.target.value)); };
$('play').onclick = () => {
  if (timer) return stop();
  let n = Number($('slider').value) >= route.boxes.length ? 0 : Number($('slider').value);
  show(n);
  $('play').textContent = 'Pause';
  timer = setInterval(() => { show(++n); if (n >= route.boxes.length) stop(); }, 140);
};
showTruck(0);

try {
  const THREE = await import('https://unpkg.com/three@0.164.1/build/three.module.min.js');
  const box = $('scene'), renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  $('message').remove();
  box.prepend(renderer.domElement);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100), truck = new THREE.Group(), load = new THREE.Group();
  scene.add(new THREE.AmbientLight(0xffffff, 1.6), truck);
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(3, 6, 5);
  scene.add(sun);
  truck.add(load);
  const edge = getComputedStyle(document.documentElement).getPropertyValue('--edge').trim();
  truck.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, H, W)), new THREE.LineBasicMaterial({ color: edge })));
  const label = (text, x, y, z) => {
    const c = document.createElement('canvas'), g = c.getContext('2d');
    c.width = 256; c.height = 64;
    g.font = '600 34px Barlow, system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = edge;
    g.fillText(text, 128, 32);
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true }));
    s.position.set(x, y, z); s.scale.set(0.8, 0.2, 1);
    truck.add(s);
  };
  label(`${L.toFixed(1)} m`, 0, -H / 2 - 0.15, W / 2 + 0.1);
  label(`${W.toFixed(1)} m`, L / 2 + 0.3, -H / 2 - 0.1, 0);
  label(`${H.toFixed(1)} m`, -L / 2 - 0.3, 0, W / 2);

  let yaw = -0.5, pitch = 0.35;
  draw = () => { truck.rotation.set(pitch, yaw, 0, 'XYZ'); renderer.render(scene, camera); };
  const resize = () => {
    const w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.position.set(0, 0, Math.max(5.4, 8.2 / camera.aspect));
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    draw();
  };
  new ResizeObserver(resize).observe(box);

  rebuild = () => {
    for (const m of meshes) { m.geometry.dispose(); m.material.dispose(); m.children[0].geometry.dispose(); m.children[0].material.dispose(); }
    load.clear();
    const index = new Map(route.stops.map((s, k) => [s.customer, k]));
    meshes = route.boxes.map(b => {  // the packer's z is up; here y is up
      const g = new THREE.BoxGeometry(b.l * M, b.h * M, b.w * M);
      const [h, s, l] = hsl(index.get(b.customer), route.stops.length);
      const paint = new THREE.Color().setHSL(h / 360, s / 100, l / 100, THREE.SRGBColorSpace);
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: paint, roughness: 0.7, transparent: true }));
      m.position.set((b.x + b.l / 2) * M - L / 2, (b.z + b.h / 2) * M - H / 2, (b.y + b.w / 2) * M - W / 2);
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0x10161c, transparent: true, opacity: 0.6 })));
      m.userData = b;
      load.add(m);
      return m;
    });
  };

  let down = null, moved = false;
  const canvas = renderer.domElement, ray = new THREE.Raycaster();
  canvas.onpointerdown = e => { down = [e.clientX, e.clientY]; moved = false; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => {
    if (!down) return;
    const dx = e.clientX - down[0], dy = e.clientY - down[1];
    if (!moved && Math.hypot(dx, dy) < 4) return;
    moved = true;
    yaw += dx * 0.008;
    pitch = Math.max(-0.2, Math.min(1.4, pitch + dy * 0.008));
    down = [e.clientX, e.clientY];
    draw();
  };
  canvas.onpointercancel = () => { down = null; };
  canvas.onpointerup = e => {
    down = null;
    if (moved) return;
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), camera);
    const hit = ray.intersectObjects(meshes.filter(m => m.visible && m.material.depthWrite), false)[0];
    if (!hit) return choose(null);
    const b = hit.object.userData;
    choose(b.customer);
    $('info').textContent = `Customer ${b.customer}, box ${b.box_id}: ${Math.round(b.l)} × ${Math.round(b.w)} × ${Math.round(b.h)} mm as loaded`;
  };
  resize();
  showTruck(Number($('truck').value));
} catch (error) {
  console.error(error);
  const m = $('message') || $('scene').appendChild(Object.assign(document.createElement('div'), { id: 'message' }));
  m.textContent = 'The 3D view could not start. It needs internet access (for Three.js) and a browser with WebGL.';
}
</script></body></html>"""


def viewer(problem: dict[str, Any], answer: dict[str, Any]) -> str:
    data = {"truck": CONTAINER, "routes": answer["routes"],
            "orders": {c["customer_id"]: len(c["assigned_boxes"]) for c in problem["customers"][1:]}}
    # "<" never appears in the page's data, so no name in a file can end the script and start its own.
    page = PAGE.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    return (f'<iframe class="trucks" title="3D view of the loaded trucks: {METHODS[answer["method"]]}" sandbox="allow-scripts" '
            f'style="width:100%;height:{HEIGHT}px;border:1px solid var(--border-color-primary);border-radius:8px" '
            f'srcdoc="{escape(page, quote=True)}"></iframe>')
