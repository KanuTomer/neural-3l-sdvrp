"""The route explorer: one method's routes on a map, and the chosen truck loaded in 3D.

Click or point at a route on the map (or a truck button under it) to pick a truck; its stops get numbers and the
other routes fade. The 3D view then loads that truck: the boxes fly in one by one, in the order the packer placed
them, as in the dissertation demo (GA-based-Truck-Loading@0d8cfa5, truck_loading/visualization/viewer.py), whose
look this page also borrows. A slider, play, replay and speed control the loading; clicking a box or a stop picks
out that customer's order. With the loading rules, fragile boxes are striped and every truck shows its weight.

The explorer is a separate page in an iframe, the only place the app may run scripts. Names from an uploaded file
are only ever shown as plain text, and the iframe is sandboxed. Three.js is loaded from unpkg.com, so the 3D half
needs internet access; the map works without it.
"""
from __future__ import annotations

import json
from html import escape
from typing import Any

from routing3l.instances import CONTAINER, GRID
from routing3l.solve import METHODS

HEIGHT = 640  # px; phones stack the two halves, see .trucks in app/pictures.py

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=M+PLUS+Code+Latin:wght@400;500;600;700&family=VT323&display=swap">
<style>
:root { --line: rgba(255,255,255,.12); --text: #f4f7f9; --muted: #9da8b2; --teal: #22d3c5; --amber: #f7c948; --coral: #ff6b5f; color-scheme: dark; }
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.12fr); gap: 12px; padding: 12px; overflow: hidden; color: var(--text);
       font: 13px/1.45 "M PLUS Code Latin", ui-monospace, monospace;
       background: radial-gradient(circle at 16% 10%, rgba(34,211,197,.15), transparent 28%),
                   radial-gradient(circle at 86% 16%, rgba(247,201,72,.10), transparent 24%), linear-gradient(180deg, #0e1418, #080b0e); }
section { position: relative; display: flex; flex-direction: column; min-width: 0; min-height: 0; border: 1px solid var(--line); border-radius: 12px; background: rgba(5,10,14,.55); }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 2px 10px; padding: 10px 14px 4px; }
h2 { margin: 0; font: 400 27px/1 VT323, monospace; }
header p { margin: 0; color: var(--muted); }
#map { flex: 1; min-height: 0; width: 100%; display: block; }
#map .route { cursor: pointer; transition: opacity .2s; }
#map .route.faded { opacity: .3; }
#map .line { fill: none; stroke-width: 6; stroke-linejoin: round; stroke-linecap: round; }
#map .route.on .line { stroke-width: 9; }
#map .hit { fill: none; stroke: transparent; stroke-width: 30; }
#map .customer { fill: #dfe7ec; }
#map .split { fill: #0b1013; stroke: var(--coral); stroke-width: 6; }
#map .depot { fill: var(--amber); stroke: #0b1013; stroke-width: 4; }
#map .order circle { fill: #0b1013; stroke-width: 4; }
#map .order text { fill: #fff; font: 700 24px "M PLUS Code Latin", monospace; text-anchor: middle; dominant-baseline: central; }
#map .grid { stroke: rgba(255,255,255,.05); stroke-width: 2; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 14px 12px; }
button { font: inherit; color: var(--text); background: rgba(255,255,255,.05); border: 1px solid var(--line); border-radius: 999px; padding: 4px 11px; cursor: pointer; }
button:hover { border-color: rgba(34,211,197,.55); background: rgba(34,211,197,.12); }
button[aria-pressed=true] { border-color: var(--teal); background: rgba(34,211,197,.2); }
button:focus-visible, input:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }
.chips i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.key { display: flex; flex-wrap: wrap; gap: 2px 14px; padding: 0 14px 10px; color: var(--muted); font-size: 12px; }
.key b { display: inline-block; width: 10px; height: 10px; margin-right: 5px; vertical-align: -1px; }
#scene { position: relative; flex: 1; min-height: 0; touch-action: none; cursor: grab; }
#scene canvas { display: block; }
#message { position: absolute; inset: 0; display: grid; place-items: center; padding: 24px; text-align: center; color: var(--muted); }
#info { position: absolute; left: 12px; right: 12px; bottom: 8px; color: var(--muted); pointer-events: none; }
[hidden] { display: none !important; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; padding: 8px 14px 4px; }
.controls label { display: flex; align-items: center; gap: 8px; flex: 1 1 180px; color: var(--muted); }
input[type=range] { flex: 1; accent-color: var(--teal); }
#play { min-width: 74px; border-color: rgba(247,201,72,.6); color: var(--amber); }
#stops { max-height: 112px; overflow-y: auto; padding-top: 2px; }
#stops small { color: var(--muted); margin-left: 4px; }
@media (max-width: 700px) { body { grid-template-columns: 1fr; grid-template-rows: minmax(0, .95fr) minmax(0, 1.05fr); overflow-y: auto; } }
@media (prefers-reduced-motion: reduce) { #map .route { transition: none; } }
</style></head><body>
<section aria-label="Route map">
  <header><h2 id="title"></h2><p id="totals"></p></header>
  <svg id="map" role="img" aria-label="Map of the routes"></svg>
  <div class="chips" id="trucks" role="group" aria-label="Trucks"></div>
  <div class="key"><span><b style="background:var(--amber)"></b>Depot</span><span><b style="background:#dfe7ec;border-radius:50%"></b>Customer</span>
    <span><b style="border:2px solid var(--coral);border-radius:50%"></b>Order split between trucks</span><span>Numbers: the chosen truck's stops, in order</span></div>
</section>
<section aria-label="The chosen truck in 3D">
  <header><h2 id="truck"></h2><p id="facts"></p></header>
  <div id="scene"><div id="message">Loading the 3D view…</div><div id="info"></div></div>
  <div class="key" id="fragile" hidden><span><b style="background:repeating-linear-gradient(45deg,#dfe7ec 0 2px,#46535c 2px 4px)"></b>Striped: fragile. Only fragile boxes may stand on it.</span></div>
  <div class="controls">
    <button id="play">Play</button><button id="replay">Replay</button>
    <span role="group" aria-label="Speed"><button class="speed" data-speed="1" aria-pressed="true">1×</button> <button class="speed" data-speed="2">2×</button> <button class="speed" data-speed="4">4×</button></span>
    <label>Boxes <span id="count"></span><input id="slider" type="range" min="0" aria-label="Boxes loaded"></label>
  </div>
  <div class="chips" id="stops" role="group" aria-label="Stops of this truck"></div>
</section>
<script type="module">
const data = __DATA__;
const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg', SIZE = data.grid + 2 * data.edge;
const TRUCKS = ['#22d3c5', '#f7c948', '#ff6b5f', '#8ab4ff', '#b48cff', '#7ee081', '#ff9f43', '#ff7ac6', '#c3d0da', '#4fd1ff'];
const truckColour = i => TRUCKS[i % TRUCKS.length];
const hsl = (i, n) => [Math.round(360 * i / n + 175) % 360, 62, i % 2 ? 48 : 62];  // a colour for each stop
const stopColour = (i, n) => { const [h, s, l] = hsl(i, n); return `hsl(${h} ${s}% ${l}%)`; };
const at = new Map(data.customers.map(c => [c.id, [c.x + data.edge, data.grid - c.y + data.edge]]));
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const svg = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent && parent.append(e); return e; };
const visits = new Map();
data.routes.forEach((r, i) => r.stops.forEach(s => visits.set(s.customer, [...(visits.get(s.customer) || []), i + 1])));

// --- the map ---------------------------------------------------------------------------------
$('title').textContent = data.method;
$('totals').textContent = `${data.routes.length} trucks, distance ${Math.round(data.total).toLocaleString('en')}`;
const map = $('map');
map.setAttribute('viewBox', `0 0 ${SIZE} ${SIZE}`);
for (let g = 0; g <= data.grid; g += 250) {
  svg('line', { class: 'grid', x1: data.edge, x2: data.grid + data.edge, y1: g + data.edge, y2: g + data.edge }, map);
  svg('line', { class: 'grid', y1: data.edge, y2: data.grid + data.edge, x1: g + data.edge, x2: g + data.edge }, map);
}
const depot = at.get(0);
const routes = data.routes.map((r, i) => {
  const g = svg('g', { class: 'route' }, map);
  const points = [depot, ...r.stops.map(s => at.get(s.customer)), depot].map(p => p.join(',')).join(' ');
  svg('title', {}, g).textContent = `Truck ${i + 1}: ${r.stops.length} stops, distance ${Math.round(r.distance).toLocaleString('en')}, ${Math.round(r.fill * 100)}% full`;
  const line = svg('polyline', { class: 'line', points, stroke: truckColour(i) }, g);
  svg('polyline', { class: 'hit', points }, g);
  g.onpointerenter = () => highlight(i);
  g.onpointerleave = () => highlight(chosenTruck);
  g.onclick = () => pickTruck(i);
  return { g, line };
});
for (const c of data.customers.slice(1)) {
  const [x, y] = at.get(c.id), trucks = visits.get(c.id) || [], split = trucks.length > 1;
  const dot = svg('circle', { class: split ? 'split' : 'customer', cx: x, cy: y, r: split ? 14 : 9 }, map);
  svg('title', {}, dot).textContent = `Customer ${c.id}: ${c.boxes} boxes, ${split ? 'split between trucks ' : 'truck '}${trucks.join(' and ')}`;
}
const order = svg('g', { class: 'order' }, map);
svg('title', {}, svg('rect', { class: 'depot', x: depot[0] - 17, y: depot[1] - 17, width: 34, height: 34 }, map)).textContent = 'Depot';

// The routes draw in one after another, and the first truck loads, once the explorer is on screen.
let seen = still;
routes.forEach(({ line }) => {
  if (still) return;
  const length = line.getTotalLength();
  Object.assign(line.style, { strokeDasharray: length, strokeDashoffset: length });
});
const begin = () => {
  routes.forEach(({ line }, i) => {
    const length = line.getTotalLength();
    line.animate([{ strokeDashoffset: length }, { strokeDashoffset: 0 }],
                 { duration: 700, delay: 140 + i * 260, easing: 'ease-in-out', fill: 'forwards' });
  });
  play();
};

data.routes.forEach((r, i) => {
  const b = document.createElement('button'), dot = document.createElement('i');
  dot.style.background = truckColour(i);
  b.append(dot, `Truck ${i + 1}`);
  b.onclick = () => pickTruck(i);
  $('trucks').append(b);
});

let chosenTruck = 0;
function highlight(i) {
  routes.forEach(({ g }, k) => { g.classList.toggle('faded', k !== i); g.classList.toggle('on', k === i); });
  order.replaceChildren();
  data.routes[i].stops.forEach((s, k) => {
    const [x, y] = at.get(s.customer), g = svg('g', {}, order);
    svg('circle', { cx: x, cy: y, r: 17, stroke: truckColour(i) }, g);
    svg('text', { x, y }, g).textContent = k + 1;
  });
}

// --- the truck in 3D -------------------------------------------------------------------------
const STAGGER = 0.09, FLIGHT = 0.7;  // seconds between boxes, and for one box to fly in, at 1x
let route, chosen = null, elapsed = 0, playing = false, speed = 1, last = 0;
let three = null;  // filled in once Three.js has loaded
const endOf = n => n ? (n - 1) * STAGGER + FLIGHT : 0;  // when box n has landed
const kg = w => Math.round(w).toLocaleString('en');
$('fragile').hidden = data.maxWeight === null;
const landed = () => route.boxes.filter((b, i) => elapsed >= i * STAGGER + FLIGHT).length;

function pickTruck(i) {
  chosenTruck = i;
  highlight(i);
  [...$('trucks').children].forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
  route = data.routes[i];
  chosen = null;
  $('truck').textContent = `Truck ${i + 1} of ${data.routes.length}`;
  $('facts').textContent = `${route.stops.length} stops, ${route.boxes.length} boxes, ${Math.round(route.fill * 100)}% full`
    + (data.maxWeight === null ? '' : `, ${kg(route.weight)} of ${kg(data.maxWeight)} kg`);
  $('stops').replaceChildren(...route.stops.map((s, k) => {
    const b = document.createElement('button'), dot = document.createElement('i'), small = document.createElement('small');
    dot.style.background = stopColour(k, route.stops.length);
    small.textContent = s.whole_order ? `${s.boxes.length} boxes` : `${s.boxes.length} of ${data.orders[s.customer]} boxes`;
    b.append(dot, `${k + 1}. Customer ${s.customer}`, small);
    b.onclick = () => choose(chosen === s.customer ? null : s.customer);
    return b;
  }));
  $('slider').max = route.boxes.length;
  three && three.build();
  elapsed = 0;
  still ? jump(route.boxes.length) : seen ? play() : draw();
  choose(null);
}
function choose(customer) {
  chosen = customer;
  [...$('stops').children].forEach((b, k) => b.setAttribute('aria-pressed', String(route.stops[k].customer === chosen)));
  three && three.paint();
  $('info').textContent = chosen === null ? 'Drag to turn the truck. Click a box or a stop to pick out that order.'
                                          : `Customer ${chosen} is picked out. Click it again to show every order.`;
  draw();
}
function draw() {
  const n = landed();
  $('count').textContent = `${n} of ${route.boxes.length}`;
  $('slider').value = n;
  three && three.draw(elapsed);
}
function play() {
  if (elapsed >= endOf(route.boxes.length)) elapsed = 0;
  $('play').textContent = 'Pause';
  if (playing) return;  // the loop is already running
  playing = true; last = performance.now();
  requestAnimationFrame(tick);
}
function pause() { playing = false; $('play').textContent = elapsed >= endOf(route.boxes.length) ? 'Play' : 'Resume'; }
function jump(n) { pause(); elapsed = endOf(n); draw(); }
function tick(now) {
  if (!playing) return;
  elapsed += (now - last) / 1000 * speed; last = now;
  if (elapsed >= endOf(route.boxes.length)) { elapsed = endOf(route.boxes.length); draw(); return pause(); }
  draw();
  requestAnimationFrame(tick);
}
$('play').onclick = () => playing ? pause() : play();
$('replay').onclick = () => { elapsed = 0; play(); };
$('slider').oninput = e => jump(Number(e.target.value));
document.querySelectorAll('.speed').forEach(b => b.onclick = () => {
  speed = Number(b.dataset.speed);
  document.querySelectorAll('.speed').forEach(o => o.setAttribute('aria-pressed', String(o === b)));
});
pickTruck(0);
if (!seen) {
  const watch = new IntersectionObserver(entries => {  // without a root it watches the top page's window
    if (!entries.some(e => e.isIntersecting)) return;
    seen = true; watch.disconnect(); begin();
  }, { threshold: 0.3 });
  watch.observe(document.body);
}

try {
  const THREE = await import('https://unpkg.com/three@0.164.1/build/three.module.min.js');
  const M = 1 / 1000, [L, W, H] = [data.truck.L * M, data.truck.W * M, data.truck.H * M];
  const box = $('scene'), renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  $('message').remove();
  box.prepend(renderer.domElement);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(38, 1, 0.1, 100), truck = new THREE.Group(), load = new THREE.Group();
  scene.add(new THREE.AmbientLight(0xffffff, 1.5), truck);
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(3, 6, 5);
  scene.add(sun);
  truck.add(load);
  truck.add(new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(L, H, W)), new THREE.LineBasicMaterial({ color: 0x7ff6ef, transparent: true, opacity: .85 })));
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(L, W), new THREE.MeshBasicMaterial({ color: 0x22d3c5, transparent: true, opacity: .07, side: THREE.DoubleSide }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -H / 2;
  truck.add(floor);
  const label = (text, x, y, z) => {
    const c = document.createElement('canvas'), g = c.getContext('2d');
    c.width = 256; c.height = 64;
    g.font = '600 30px "M PLUS Code Latin", monospace'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillStyle = '#b8f5f0';
    g.fillText(text, 128, 32);
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true }));
    s.position.set(x, y, z); s.scale.set(0.8, 0.2, 1);
    truck.add(s);
  };
  label(`${L.toFixed(1)} m`, 0, -H / 2 - 0.15, W / 2 + 0.1);
  label(`${W.toFixed(1)} m`, L / 2 + 0.3, -H / 2 - 0.1, 0);
  label(`${H.toFixed(1)} m`, -L / 2 - 0.3, 0, W / 2);

  let yaw = -0.5, pitch = 0.35, meshes = [];
  const c = document.createElement('canvas'), g = c.getContext('2d');  // stripes, in the colour of the box
  c.width = c.height = 128;
  g.fillStyle = '#fff'; g.fillRect(0, 0, 128, 128);
  g.strokeStyle = '#6e6e6e'; g.lineWidth = 11;
  for (let x = -128; x < 256; x += 32) { g.beginPath(); g.moveTo(x, 140); g.lineTo(x + 152, -12); g.stroke(); }
  const stripes = new THREE.CanvasTexture(c);
  stripes.colorSpace = THREE.SRGBColorSpace;
  stripes.wrapS = stripes.wrapT = THREE.RepeatWrapping;
  stripes.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const TILE = 0.4;  // metres of box that one copy of the stripes covers, so they are equally wide on every box
  const ease = t => 1 - Math.pow(1 - t, 3);
  const render = () => { truck.rotation.set(pitch, yaw, 0, 'XYZ'); renderer.render(scene, camera); };
  three = {
    build() {
      for (const m of meshes) { m.geometry.dispose(); m.material.dispose(); m.children[0].geometry.dispose(); m.children[0].material.dispose(); }
      load.clear();
      const index = new Map(route.stops.map((s, k) => [s.customer, k]));
      meshes = route.boxes.map((b, i) => {  // the packer's z is up; here y is up
        const g = new THREE.BoxGeometry(b.l * M, b.h * M, b.w * M);
        const faces = [[b.w, b.h], [b.l, b.w], [b.l, b.h]], uv = g.attributes.uv;  // pairs of faces, 4 corners each
        for (let k = 0; k < uv.count; k++) {
          const [across, up] = faces[Math.floor(k / 8)];
          uv.setXY(k, uv.getX(k) * across * M / TILE, uv.getY(k) * up * M / TILE);
        }
        const [h, s, l] = hsl(index.get(b.customer), route.stops.length);
        const paint = new THREE.Color().setHSL(h / 360, s / 100, l / 100, THREE.SRGBColorSpace);
        const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: paint, map: b.fragile ? stripes : null, roughness: 0.6, metalness: 0.05, transparent: true }));
        m.add(new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 })));
        // Each box lands where the packer put it, after flying in from above the open back of the truck.
        m.userData = { box: b, end: new THREE.Vector3((b.x + b.l / 2) * M - L / 2, (b.z + b.h / 2) * M - H / 2, (b.y + b.w / 2) * M - W / 2),
                       start: new THREE.Vector3(L / 2 + 0.7 + (i % 3) * 0.12, H / 2 + 0.9 + (i % 4) * 0.1, ((i % 5) - 2) * 0.12) };
        load.add(m);
        return m;
      });
      this.paint();
    },
    paint() {
      for (const m of meshes) {
        const on = chosen === null || m.userData.box.customer === chosen;
        m.material.opacity = on ? 1 : 0.08;
        m.material.depthWrite = on;
        m.children[0].material.opacity = on ? 0.35 : 0.06;
      }
    },
    draw(t) {
      meshes.forEach((m, i) => {
        const p = (t - i * STAGGER) / FLIGHT;
        m.visible = p > 0;
        m.position.lerpVectors(m.userData.start, m.userData.end, ease(Math.min(1, Math.max(0, p))));
      });
      render();
    },
  };
  const resize = () => {
    const w = box.clientWidth, h = box.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.position.set(0, 0.2, Math.max(5.6, 8.4 / camera.aspect));
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    render();
  };
  new ResizeObserver(resize).observe(box);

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
    render();
  };
  canvas.onpointercancel = () => { down = null; };
  canvas.onpointerup = e => {
    down = null;
    if (moved) return;
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, 1 - (e.clientY - r.top) / r.height * 2), camera);
    const hit = ray.intersectObjects(meshes.filter(m => m.visible && m.material.depthWrite), false)[0];
    if (!hit) return choose(null);
    const b = hit.object.userData.box;
    choose(b.customer);
    $('info').textContent = `Customer ${b.customer}, box ${b.box_id}: ${Math.round(b.l)} × ${Math.round(b.w)} × ${Math.round(b.h)} mm as loaded`
      + (data.maxWeight === null ? '' : `, ${b.weight.toLocaleString('en', { maximumSignificantDigits: 3 })} kg${b.fragile ? ', fragile' : ''}`);
  };
  three.build();
  resize();
  draw();
} catch (error) {
  console.error(error);
  const m = $('message') || $('scene').appendChild(Object.assign(document.createElement('div'), { id: 'message' }));
  m.textContent = 'The 3D view could not start. It needs internet access (for Three.js) and a browser with WebGL.';
}
</script></body></html>"""


def _with_goods(routes: list[dict[str, Any]], problem: dict[str, Any]) -> list[dict[str, Any]]:
    """The routes with every box's weight and fragility, and every truck's weight."""
    goods = {b["box_id"]: {"weight": b.get("weight", 0), "fragile": b.get("fragile", False)} for b in problem["boxes"]}
    return [{**r, "weight": sum(goods[b["box_id"]]["weight"] for b in r["boxes"]),
             "boxes": [{**b, **goods[b["box_id"]]} for b in r["boxes"]]} for r in routes]


def viewer(problem: dict[str, Any], answer: dict[str, Any]) -> str:
    rules = problem.get("rules") is not None
    data = {"maxWeight": problem["container"]["max_weight"] if rules else None,
            "method": METHODS[answer["method"]], "total": answer["total_distance"], "truck": CONTAINER,
            "grid": GRID, "edge": 60, "routes": _with_goods(answer["routes"], problem) if rules else answer["routes"],
            "customers": [{"id": c["customer_id"], "x": c["x"], "y": c["y"], "boxes": len(c["assigned_boxes"])}
                          for c in problem["customers"]],
            "orders": {c["customer_id"]: len(c["assigned_boxes"]) for c in problem["customers"][1:]}}
    # "<" never appears in the page's data, so no name in a file can end the script and start its own.
    page = PAGE.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    return (f'<iframe class="trucks" title="Routes and loaded trucks: {METHODS[answer["method"]]}" sandbox="allow-scripts" '
            f'style="width:100%;height:{HEIGHT}px;border:0;border-radius:14px" srcdoc="{escape(page, quote=True)}"></iframe>')
