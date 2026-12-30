const $ = (id) => document.getElementById(id);
const nf = (v, d = 0) => v.toLocaleString("cs-CZ", { maximumFractionDigits: d });
const store = (k, v) => (v === undefined ? JSON.parse(localStorage.getItem(k) ?? "null") : localStorage.setItem(k, JSON.stringify(v)));
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter((k) => k != null));
  return node;
};

async function api(path, method = "GET", body) {
  let r;
  try {
    r = await fetch("/api/" + path, { method, headers: { "X-DroneMap": "1", ...(body && { "Content-Type": "application/json" }) }, body: body && JSON.stringify(body) });
  } catch {
    throw new Error("Program neběží. Spusťte ho znovu ikonou DroneMap na ploše.");
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || "Něco se nepovedlo. Podrobnosti jsou v souboru dronemap.log.");
  return data;
}

let toastTimer;
function toast(text, ms = 6000) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => ($("toast").hidden = true), ms);
}
const attempt = (fn) => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message); } };

/* ---------- mapa ---------- */
const BASES = {
  cuzk: { tiles: ["https://ags.cuzk.cz/arcgis1/rest/services/ORTOFOTO_WM/MapServer/tile/{z}/{y}/{x}"], maxzoom: 20, attribution: 'Ortofoto © <a href="https://cuzk.gov.cz">ČÚZK</a>' },
  esri: { tiles: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"], maxzoom: 19, attribution: "Satelit © Esri, Maxar, Earthstar Geographics" },
  osm: { tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"], maxzoom: 19, attribution: '© <a href="https://openstreetmap.org/copyright">OpenStreetMap</a>' },
};
const view = store("view") ?? { center: [15.4, 49.8], zoom: 7 };
const map = new maplibregl.Map({
  container: "map", ...view, maxZoom: 24, dragRotate: false, pitchWithRotate: false, attributionControl: false,
  style: { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#1c1e2b" } }] },
});
map.touchZoomRotate.disableRotation();
map.keyboard.disableRotation();
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
map.addControl(new maplibregl.ScaleControl({ maxWidth: 140 }), "bottom-left");
map.addControl(new maplibregl.AttributionControl({ compact: false }), "bottom-right");
map.on("moveend", () => store("view", { center: map.getCenter().toArray(), zoom: map.getZoom() }));

function setBase(name) {
  for (const k in BASES) {
    if (map.getLayer("base-" + k)) { map.removeLayer("base-" + k); map.removeSource("base-" + k); }
  }
  map.addSource("base-" + name, { type: "raster", tileSize: 256, ...BASES[name] });
  const above = map.getStyle().layers.find((l) => l.id.startsWith("f-") || l.id === "edit");
  map.addLayer({ id: "base-" + name, type: "raster", source: "base-" + name, paint: { "raster-fade-duration": 0 } }, above?.id);
  store("base", name);
}

/* ---------- geometrie: stejné vzorce jako dronemap/geo.py ---------- */
const R = 6378137, RAD = Math.PI / 180;
const toMerc = (lat, lon) => [R * lon * RAD, -R * Math.log(Math.tan(Math.PI / 4 + (lat * RAD) / 2))];
const fromMerc = (x, y) => [x / R / RAD, (2 * Math.atan(Math.exp(-y / R)) - Math.PI / 2) / RAD]; // [lon, lat]
function corners(m, p) {
  const [cx, cy] = toMerc(p.lat, p.lon), s = (p.scale * m.gsd) / Math.cos(p.lat * RAD), c = Math.cos(p.rotation * RAD), n = Math.sin(p.rotation * RAD);
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => {
    const x = (a * m.width) / 2, y = (b * m.height) / 2;
    return fromMerc(cx + s * (c * x - n * y), cy + s * (n * x + c * y));
  });
}
function fit(f) {
  const b = new maplibregl.LngLatBounds();
  corners(f.mosaic, f.place).forEach((c) => b.extend(c));
  map.fitBounds(b, { padding: { top: 60, left: 60, right: 60, bottom: editing ? 190 : 60 }, duration: matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 900 });
}

/* ---------- vrstvy letů ---------- */
let flights = [], editing = null;
const hidden = new Set(store("hidden") ?? []);
const layers = new Map(); // id -> klíč zobrazené verze
const opacity = () => $("opacity").value / 100;

function syncLayers() {
  if (!ready) return;
  const want = new Map(flights.filter((f) => f.mosaic).map((f) => [f.id, f]));
  for (const [id, key] of layers) {
    const f = want.get(id);
    if (!f || layerKey(f) !== key) { map.removeLayer("f-" + id); map.removeSource("f-" + id); layers.delete(id); }
  }
  for (const [id, f] of want) {
    if (!layers.has(id)) {
      const cs = corners(f.mosaic, f.place), lon = cs.map((c) => c[0]), lat = cs.map((c) => c[1]);
      const res = (f.mosaic.gsd * f.place.scale) / Math.cos(f.place.lat * RAD);
      map.addSource("f-" + id, {
        type: "raster", tileSize: 256, tiles: [`${location.origin}/api/flights/${id}/tiles/{z}/{x}/{y}.png?v=${encodeURIComponent(layerKey(f))}`],
        bounds: [Math.min(...lon), Math.min(...lat), Math.max(...lon), Math.max(...lat)],
        maxzoom: Math.min(24, Math.ceil(Math.log2((2 * Math.PI * R) / 256 / res))),
      });
      map.addLayer({ id: "f-" + id, type: "raster", source: "f-" + id, paint: { "raster-fade-duration": 0 } });
      layers.set(id, layerKey(f));
    }
    map.setPaintProperty("f-" + id, "raster-opacity", opacity());
    map.setLayoutProperty("f-" + id, "visibility", hidden.has(id) || editing?.f.id === id ? "none" : "visible");
  }
}
const layerKey = (f) => [f.mosaic.dir, f.place.lat, f.place.lon, f.place.scale, f.place.rotation].join("_");

/* ---------- seznam letů ---------- */
const aligning = new Set();
function card(f) {
  const working = f.state === "processing" || f.state === "queued", done = f.mosaic && !working;
  const li = el("li", { className: "flight" });
  const title = done ? el("button", { type: "button", textContent: f.name, title: "Zobrazit v mapě", onclick: () => fit(f) }) : f.name;
  const show = done && el("input", { type: "checkbox", checked: !hidden.has(f.id), ariaLabel: `Zobrazit let ${f.name}`, onchange: (e) => {
    e.target.checked ? hidden.delete(f.id) : hidden.add(f.id);
    store("hidden", [...hidden]);
    syncLayers();
  } });
  li.append(el("header", {}, el("h3", {}, title), show || null));
  if (working) {
    li.append(el("p", { className: "meta", textContent: f.state === "queued" ? f.stage : `${f.stage} · ${nf(f.progress * 100)} %` }),
      el("progress", { value: f.progress, max: 1, ariaLabel: f.stage }),
      el("div", { className: "actions" }, link("Zrušit", () => api(`flights/${f.id}/cancel`, "POST").then(refresh), "quiet")));
    return li;
  }
  if (f.state === "error") li.append(el("p", { className: "error", textContent: f.error }));
  if (done) {
    const s = f.place.scale;
    li.append(el("p", { className: "meta", textContent: `${nf((f.mosaic.area * s * s) / 1e4, 1)} ha · ${nf(f.mosaic.gsd * s * 100, 1)} cm/px · ${nf(f.frames)} snímků` }));
    if (f.note) li.append(el("p", { className: "meta good", textContent: f.note }));
    for (const w of f.warnings ?? []) li.append(el("p", { className: "meta", textContent: w }));
    const busy = aligning.has(f.id), b = link(busy ? "Hledám shodu…" : "Dorovnat podle satelitu", () => align(f));
    b.disabled = busy;
    li.append(el("div", { className: "actions" }, link("Upravit polohu", () => edit(f)), b));
    li.append(el("div", { className: "actions" }, ...[["geotiff", "GeoTIFF"], ["png", "PNG"], ["kmz", "Google Earth"]].map(([k, t]) =>
      el("a", { className: "link quiet", href: `/api/flights/${f.id}/export/${k}`, textContent: t + " ↓", download: "", onclick: () => toast("Připravuji soubor ke stažení. U velké mapy to může trvat i minutu.") })), link("Smazat", () => remove(f), "quiet")));
  } else {
    li.append(el("div", { className: "actions" }, link("Zkusit znovu", () => api(`flights/${f.id}/retry`, "POST").then(refresh)), link("Smazat", () => remove(f), "quiet")));
  }
  return li;
}
const link = (text, fn, cls = "") => el("button", { type: "button", className: "link " + cls, textContent: text, onclick: attempt(fn) });

async function align(f) {
  aligning.add(f.id); renderList();
  try { const r = await api(`flights/${f.id}/align`, "POST"); toast(r.note); } finally { aligning.delete(f.id); await refresh(); renderList(); }
}
function remove(f) {
  $("confirmText").textContent = `Smazat let „${f.name}“?`;
  const d = $("confirm");
  d.returnValue = "";
  d.onclose = attempt(async () => { if (d.returnValue === "yes") { if (editing?.f.id === f.id) stopEdit(); await api("flights/" + f.id, "DELETE"); await refresh(); } });
  d.showModal();
}
let drawn = "";
function renderList() {
  const key = JSON.stringify([flights, [...aligning]]);
  if (key === drawn) return; // nepřekreslovat, ať klávesnice neztrácí fokus
  drawn = key;
  $("flights").replaceChildren(...flights.map(card));
  $("empty").hidden = flights.length > 0;
}

let ready = false, timer, offline = false;
async function refresh() {
  clearTimeout(timer);
  try {
    const before = new Map(flights.map((f) => [f.id, f.state])), s = await api("state");
    flights = s.flights;
    $("version").textContent = s.version ? "Verze " + s.version : "";
    renderList(); syncLayers();
    for (const f of flights) if (f.state === "done" && ["processing", "queued"].includes(before.get(f.id))) { fit(f); toast(`Mapa „${f.name}“ je hotová.`); }
    if (offline) { offline = false; $("toast").hidden = true; }
    timer = setTimeout(refresh, s.busy ? 1000 : 20000);
  } catch (e) {
    offline = true; toast(e.message, 0);
    timer = setTimeout(refresh, 5000);
  }
}

/* ---------- ruční umístění ---------- */
function edit(f) {
  stopEdit();
  editing = { f, p: { ...f.place }, handles: [] };
  map.addSource("edit", { type: "image", url: `/api/flights/${f.id}/preview.webp?v=${f.mosaic.dir}`, coordinates: corners(f.mosaic, f.place) });
  map.addLayer({ id: "edit", type: "raster", source: "edit", paint: { "raster-opacity": Math.min(opacity(), 0.75), "raster-fade-duration": 0 } });
  for (let i = 0; i < 4; i++) {
    const h = new maplibregl.Marker({ element: el("div", { className: "handle" }), draggable: true }).setLngLat([0, 0]).addTo(map);
    let from;
    h.on("dragstart", () => { from = { v: polar(i), p: { ...editing.p } }; });
    h.on("drag", () => {
      const { lng, lat } = h.getLngLat(), [cx, cy] = toMerc(editing.p.lat, editing.p.lon), [x, y] = toMerc(lat, lng);
      const len = Math.hypot(x - cx, y - cy), ang = Math.atan2(y - cy, x - cx) / RAD;
      editing.p.scale = Math.min(100, Math.max(0.01, (from.p.scale * len) / from.v[0]));
      editing.p.rotation = wrap(from.p.rotation + ang - from.v[1]);
      place();
    });
    editing.handles.push(h);
  }
  $("placerName").textContent = f.name;
  $("placer").hidden = false;
  place(); syncLayers(); fit(f);
}
const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;
function polar(i) {
  const [lon, lat] = corners(editing.f.mosaic, editing.p)[i], [x, y] = toMerc(lat, lon), [cx, cy] = toMerc(editing.p.lat, editing.p.lon);
  return [Math.hypot(x - cx, y - cy), Math.atan2(y - cy, x - cx) / RAD];
}
function place(fromInput) {
  const cs = corners(editing.f.mosaic, editing.p);
  map.getSource("edit").setCoordinates(cs);
  editing.handles.forEach((h, i) => h.setLngLat(cs[i]));
  if (!fromInput) { $("rot").value = editing.p.rotation.toFixed(1); $("scale").value = (editing.p.scale * 100).toFixed(1); }
}
function stopEdit() {
  if (!editing) return;
  editing.handles.forEach((h) => h.remove());
  map.removeLayer("edit"); map.removeSource("edit");
  editing = null;
  $("placer").hidden = true;
  map.getCanvas().style.cursor = "";
  syncLayers();
}
// Rastrové vrstvy nevysílají události myši, zásah do mozaiky se proto počítá tady.
function hits(lngLat) {
  if (!editing) return false;
  const [x, y] = toMerc(lngLat.lat, lngLat.lng), [cx, cy] = toMerc(editing.p.lat, editing.p.lon), m = editing.f.mosaic;
  const s = (editing.p.scale * m.gsd) / Math.cos(editing.p.lat * RAD), c = Math.cos(editing.p.rotation * RAD), n = Math.sin(editing.p.rotation * RAD);
  return Math.abs(c * (x - cx) + n * (y - cy)) < (s * m.width) / 2 && Math.abs(c * (y - cy) - n * (x - cx)) < (s * m.height) / 2;
}
map.on("mousemove", (e) => { if (editing) map.getCanvas().style.cursor = hits(e.lngLat) ? "move" : ""; });
for (const [down, move, up] of [["mousedown", "mousemove", "mouseup"], ["touchstart", "touchmove", "touchend"]]) {
  map.on(down, (e) => {
    if (!hits(e.lngLat) || e.points?.length > 1 || e.originalEvent.button > 0 || e.originalEvent.target.closest(".handle")) return;
    e.preventDefault();
    const a = toMerc(e.lngLat.lat, e.lngLat.lng), c = toMerc(editing.p.lat, editing.p.lon);
    const go = (ev) => {
      if (!editing) return;
      const b = toMerc(ev.lngLat.lat, ev.lngLat.lng);
      [editing.p.lon, editing.p.lat] = fromMerc(c[0] + b[0] - a[0], c[1] + b[1] - a[1]);
      place();
    };
    map.on(move, go);
    window.addEventListener(up, () => map.off(move, go), { once: true });
  });
}
$("rot").oninput = (e) => { if (e.target.validity.valid && e.target.value) { editing.p.rotation = wrap(+e.target.value); place(true); } };
$("scale").oninput = (e) => { if (e.target.validity.valid && e.target.value) { editing.p.scale = +e.target.value / 100; place(true); } };
$("placeCancel").onclick = stopEdit;
$("placeSave").onclick = attempt(async () => {
  const { f, p } = editing;
  await api("flights/" + f.id, "PATCH", { place: p });
  await refresh();
  stopEdit();
});

/* ---------- nový let ---------- */
let videos = [];
const time = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
$("add").onclick = () => {
  videos = [];
  $("form").reset(); $("videos").replaceChildren(); $("settings").hidden = true; $("formError").textContent = ""; $("start").disabled = true;
  $("dialog").showModal();
};
$("close").onclick = () => $("dialog").close();
const formTry = (fn) => async (e) => { $("formError").textContent = ""; try { await fn(e); } catch (x) { $("formError").textContent = x.message; } };

async function load(paths) {
  if (!paths.length) return;
  $("pick").disabled = true;
  try {
    videos = (await api("probe", "POST", { paths })).videos.map((v) => ({ ...v, start: 0, end: v.duration }));
  } finally { $("pick").disabled = false; }
  $("videos").replaceChildren(...videos.map(videoRow));
  const gps = videos.every((v) => v.gps), hasLoc = videos.some((v) => v.location), h = videos.find((v) => v.altitude)?.altitude;
  $("name").value ||= videos[0].name.replace(/\.\w+$/, "");
  $("height").value = h ? Math.round(h) : 100;
  $("gpsNote").textContent = gps
    ? "Video obsahuje GPS, mapa se umístí sama. Vzlet a přistání program vynechá podle výšky."
    : hasLoc
      ? "Video obsahuje polohu startu, program zkusí mapu sám dorovnat podle satelitu. Ořízněte vzlet a přistání."
      : "Video neobsahuje GPS. Program zkusí mapu dorovnat podle satelitu v zobrazeném okolí; zadejte přibližnou výšku a ořízněte vzlet i přistání.";
  $("settings").hidden = false;
  $("start").disabled = false;
}
function videoRow(v) {
  const img = el("img", { alt: "" }), out = el("span", { className: "small" });
  let wait;
  const show = (t) => { clearTimeout(wait); wait = setTimeout(() => (img.src = `/api/frame?path=${encodeURIComponent(v.path)}&t=${t}`), 150); };
  const label = () => (out.textContent = `Použije se ${time(v.start)}–${time(v.end)} z ${time(v.duration)}`);
  const slider = (key, text) => {
    const i = el("input", { type: "range", min: 0, max: v.duration, step: 0.5, value: v[key], oninput: () => {
      v[key] = key === "start" ? Math.min(+i.value, v.end - 1) : Math.max(+i.value, v.start + 1);
      i.value = v[key]; label(); show(Math.min(v[key], v.duration - 0.5));
    } });
    return el("label", { className: "field" }, el("span", { textContent: text }), i);
  };
  label(); show(v.duration / 2);
  return el("div", { className: "video" }, img, el("div", {}, el("b", { textContent: v.name }), out, slider("start", "Začátek"), slider("end", "Konec")));
}
$("pick").onclick = formTry(async () => load((await api("pick", "POST")).paths));
$("path").onchange = formTry(async (e) => { if (e.target.value.trim()) await load([e.target.value]); });
$("path").onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } };
$("form").onsubmit = (e) => {
  e.preventDefault();
  formTry(async () => {
    $("start").disabled = true;
    try {
      const c = map.getCenter(), gps = videos.every((v) => v.gps), hasLoc = videos.some((v) => v.location);
      await api("flights", "POST", { name: $("name").value, detail: +$("detail").value, centre: [c.lat, c.lng],
        height: +$("height").value || null, videos: videos.map(({ path, start, end }) => ({ path, start, end })) });
      $("dialog").close();
      if (!gps && !hasLoc && map.getZoom() < 13) toast("Mapa se položí doprostřed zobrazeného místa. Po dokončení ji případně posuňte blíž.", 9000);
      await refresh();
    } finally { $("start").disabled = false; }
  })();
};

/* ---------- ovládání podkladu ---------- */
$("opacity").oninput = () => { $("opacityValue").textContent = $("opacity").value + " %"; syncLayers(); if (editing) map.setPaintProperty("edit", "raster-opacity", opacity()); };
$("search").onsubmit = attempt(async (e) => {
  e.preventDefault();
  const q = $("query").value.trim(), ll = q.match(/^(-?\d+(?:\.\d+)?)\s*[°N]*\s*[,; ]\s*(-?\d+(?:\.\d+)?)\s*[°E]*$/);
  if (!q) return;
  if (ll) return void map.jumpTo({ center: [+ll[2], +ll[1]], zoom: 17 });
  const r = await fetch("https://nominatim.openstreetmap.org/search?format=json&limit=1&accept-language=cs&q=" + encodeURIComponent(q)).then((x) => x.json()).catch(() => { throw new Error("Vyhledávání teď není dostupné. Zkontrolujte připojení k internetu."); });
  if (!r.length) throw new Error(`Místo „${q}“ se nenašlo.`);
  const [s, n, w, x] = r[0].boundingbox.map(Number);
  map.fitBounds([[w, s], [x, n]], { maxZoom: 17, duration: 0 });
});
for (const i of document.querySelectorAll("[name=base]")) i.onchange = () => setBase(i.value);

map.once("load", () => {
  ready = true;
  const base = store("base") ?? "cuzk";
  document.querySelector(`[name=base][value=${base}]`).checked = true;
  setBase(base); syncLayers();
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
refresh();
