"use strict";
{
const $ = id => document.getElementById(id), FIT = 320, BIG = 1600, EDIT = 900;
const PHOTOS = [["cat", "Cat"], ["coffee", "Coffee"], ["rocket", "Rocket"]];
const NONE = { crop: 0, tilt: 0, dark: 0, cover: 0, shrink: 0, filter: false, screen: false, mirror: false };
const SLIDERS = [["crop", "Crop away", 90, "%"], ["tilt", "Tilt", 180, "°"], ["dark", "Darken", 97, "%"], ["cover", "Cover up", 90, "%"], ["shrink", "Shrink", 97, "%"]];
const SWITCHES = [["filter", "Colour filter"], ["screen", "Screenshot"], ["mirror", "Mirror"]];
const PRESETS = [
  ["Several at once", { crop: 24, tilt: 12, cover: 16, filter: true }], ["Cropped", { crop: 60 }], ["Tilted", { tilt: 24 }], ["Drawn on", { cover: 30 }],
  ["In a screenshot", { screen: true, crop: 15 }], ["Tiny", { shrink: 85 }], ["Too much", { crop: 72, dark: 88, cover: 55, tilt: 40 }],
];
let engine, original, edit = { ...NONE, ...PRESETS[0][1] }, own = null, photo = "cat", result = null, waiting = false, target = "B";

const sheet = (w, h) => Object.assign(document.createElement("canvas"), { width: Math.max(1, Math.round(w)), height: Math.max(1, Math.round(h)) });
const pen = c => c.getContext("2d", { willReadFrequently: true });
function fitted(im, most) {   // any image as a canvas, no longer than `most`
  const w = im.naturalWidth || im.width, h = im.naturalHeight || im.height, k = Math.min(1, most / Math.max(w, h)), c = sheet(w * k, h * k), p = pen(c);
  p.fillStyle = "#fff"; p.fillRect(0, 0, c.width, c.height); p.imageSmoothingQuality = "high"; p.drawImage(im, 0, 0, c.width, c.height);
  return c;
}

function edited(src, e) {   // the original with every chosen change made to it
  const keep = 1 - e.crop / 100, sw = src.width * keep, sh = src.height * keep, k = Math.min(1, EDIT / Math.max(src.width, src.height)) * (1 - e.shrink / 100);
  let c = sheet(sw * k, sh * k), p = pen(c), w = c.width, h = c.height;
  p.imageSmoothingQuality = "high";
  if (e.mirror) p.setTransform(-1, 0, 0, 1, w, 0);
  p.drawImage(src, (src.width - sw) * .55, (src.height - sh) * .45, sw, sh, 0, 0, w, h); p.resetTransform();
  if (e.filter || e.dark) {
    const d = p.getImageData(0, 0, w, h), v = d.data, m = 1 - e.dark / 100, t = [];
    for (let i = 0; i < 256; i++) { const x = i / 255, f = e.filter ? Math.min(1, Math.max(0, (x - .5) * 1.45 + .5)) : x; t.push(f); }
    for (let i = 0; i < v.length; i += 4) {
      let r = v[i], g = v[i + 1], b = v[i + 2];
      if (e.filter) { const y = t[(r * 77 + g * 150 + b * 29) >> 8]; r = r * .25 + .75 * (50 + 205 * y); g = g * .25 + .75 * (10 + 210 * y); b = b * .25 + .75 * (70 + 100 * y); }
      v[i] = r * m; v[i + 1] = g * m; v[i + 2] = b * m;
    }
    p.putImageData(d, 0, 0);
  }
  if (e.cover) {
    const y = h * (1 - e.cover / 100), s = Math.min(h - y, w * .16) * .7;
    p.fillStyle = "#ffd600"; p.fillRect(0, y, w, h - y); p.fillStyle = "#111"; p.font = `800 ${s}px system-ui, sans-serif`; p.textAlign = "center"; p.textBaseline = "middle"; p.fillText("SALE TODAY", w / 2, (y + h) / 2, w * .94);
  }
  if (e.tilt) {
    const a = e.tilt * Math.PI / 180, s = Math.abs(Math.sin(a)), o = Math.abs(Math.cos(a)), n = sheet(w * o + h * s, w * s + h * o), q = pen(n);
    q.fillStyle = "#f3f3f3"; q.fillRect(0, 0, n.width, n.height); q.translate(n.width / 2, n.height / 2); q.rotate(a); q.drawImage(c, -w / 2, -h / 2); c = n; w = c.width; h = c.height;
  }
  if (e.screen) {
    const u = w / 100, n = sheet(w, h + 62 * u), q = pen(n), top = 26 * u, y = top + h;
    q.fillStyle = "#121214"; q.fillRect(0, 0, w, n.height); q.drawImage(c, 0, top); q.textBaseline = "middle"; q.fillStyle = "#fff"; q.font = `600 ${4.6 * u}px system-ui, sans-serif`;
    q.fillText("9:41", 5 * u, 5 * u); q.fillText("photos_daily", 17 * u, 18 * u); q.fillText("1,204 likes", 5 * u, y + 8 * u); q.fillStyle = "#bbb"; q.font = `${4.2 * u}px system-ui, sans-serif`; q.fillText("look at this one", 5 * u, y + 16 * u);
    q.fillStyle = "#5a78c8"; q.beginPath(); q.arc(9.5 * u, 18 * u, 5 * u, 0, 7); q.fill(); q.fillStyle = "#ccc"; q.fillRect(35 * u, y + 30 * u, 30 * u, u); c = n;
  }
  return c;
}

function give(k, c) {
  const d = pen(c).getImageData(0, 0, c.width, c.height).data, at = engine.room(d.length);
  new Uint8Array(engine.memory.buffer).set(d, at); engine.open_rgba(k, at, c.width, c.height);
}
function show(id, c) { const v = $(id); v.width = c.width; v.height = c.height; v.getContext("2d").drawImage(c, 0, 0); }

let B;
function run() {
  waiting = false;
  B = own || edited(original, edit); show("B", B);
  if (!engine) return;
  give(1, B);
  const found = engine.compare(), r = [...new Float64Array(engine.memory.buffer, found, 14)], s = Math.round(r[0] * 10) / 10, copy = s >= 50, plain = !own && Object.values(edit).every(x => !x);
  result = { how: copy ? r[1] : 0, map: r.slice(4, 10), size: r.slice(10, 14) };
  $("score").textContent = s >= 99.95 ? 100 : Math.floor(s); $("word").textContent = copy ? "Copy" : own ? "No match" : "Missed";
  $("needle").style.width = s + "%"; $("stage").classList.toggle("copy", copy);
  $("why").textContent = r[1] === 4 ? "At least one of these pictures is blank, so there is nothing to compare."
    : copy ? r[1] === 1 ? plain ? "Nothing has been changed yet. Pick an edit below." : "The whole picture matches at first glance." : `${r[3]} matching spots agree on where one picture sits in the other.`
    : own ? r[3] >= 4 ? "A few spots look alike, but not enough to call it a copy." : "50 or more would count as a copy."
    : edit.mirror ? "samepic does not look for mirrored pictures." : "That was too much for it. 50 or more counts as a copy.";
  lay();
}
function lay() {   // draw one picture over the other, where the engine says it goes
  const hit = result && result.how > 0 && result.how < 4; $("over").classList.toggle("hit", !!hit);
  if (!hit) return;
  const z = result.size; let m = result.map, back = result.how === 3;
  const [t0, t1, u0, u1] = back ? [2, 3, 0, 1] : [0, 1, 2, 3], d = m[0] * m[4] - m[1] * m[3];
  if (Math.abs(d) * z[t0] * z[t1] > z[u0] * z[u1] * 1.02) {   // the larger one goes underneath: turn the map round
    m = [m[4] / d, -m[1] / d, (m[1] * m[5] - m[4] * m[2]) / d, -m[3] / d, m[0] / d, (m[3] * m[2] - m[0] * m[5]) / d]; back = !back;
  }
  const [top, under] = back ? [B, original] : [original, B], [ta, tb, ua, ub] = back ? [2, 3, 0, 1] : [0, 1, 2, 3], c = $("O"), k = Math.min(1.6, 960 / Math.max(under.width, under.height)) ; c.width = Math.round(under.width * k); c.height = Math.round(under.height * k);
  const p = c.getContext("2d"), fx = c.width / z[ua], fy = c.height / z[ub], at = (x, y) => [(m[0] * x + m[1] * y + m[2]) * fx, (m[3] * x + m[4] * y + m[5]) * fy], w = z[ta], h = z[tb];
  p.imageSmoothingQuality = "high"; p.drawImage(under, 0, 0, c.width, c.height);
  const cut = c.width * $("wipe").value / 100, line = Math.max(3, c.width / 160);
  p.save(); p.beginPath(); p.rect(0, 0, cut, c.height); p.clip();
  p.transform(m[0] * fx, m[3] * fy, m[1] * fx, m[4] * fy, m[2] * fx, m[5] * fy); p.drawImage(top, 0, 0, w, h); p.restore();
  p.strokeStyle = "#38e0d0"; p.lineWidth = line; p.lineJoin = "round"; p.beginPath(); [[0, 0], [w, 0], [w, h], [0, h]].forEach((q, i) => p[i ? "lineTo" : "moveTo"](...at(...q))); p.closePath(); p.stroke();
  p.fillStyle = "#fff"; p.fillRect(cut - line / 2, 0, line, c.height);
  $("nameO").textContent = own ? back ? "Second laid over first" : "First laid over second" : back ? "Edit laid over original" : "Original laid over edit";
}
const soon = () => { if (!waiting) { waiting = true; requestAnimationFrame(run); } };

function sync() {
  for (const [k, , , unit] of SLIDERS) { $(k).value = edit[k]; $(k + "V").textContent = edit[k] + unit; }
  for (const [k] of SWITCHES) $(k).setAttribute("aria-pressed", edit[k]);
  const same = (a, b) => Object.keys(NONE).every(k => a[k] === b[k]);
  document.querySelectorAll("#presets [data-i]").forEach(b => b.setAttribute("aria-pressed", same(edit, { ...NONE, ...PRESETS[b.dataset.i][1] })));
  document.querySelectorAll("#photos .pic").forEach(b => b.setAttribute("aria-pressed", photo === b.dataset.p));
  $("tools").hidden = !!own; $("back").hidden = !own; $("nameB").textContent = own ? "Second picture" : "Your edit"; $("pickB").textContent = own ? "Another file" : "Pick a file"; $("note").textContent = "";
  document.querySelector(".a figcaption").textContent = own ? "First picture" : "Original";
}
function setOriginal(c, name) { original = c; photo = name; show("A", c); if (engine) give(0, c); sync(); soon(); }
const loadImage = url => new Promise((yes, no) => { const i = new Image(); i.onload = () => yes(i); i.onerror = no; i.src = url; });

async function take(f, where) {
  if (!f) return;
  const url = URL.createObjectURL(f);
  try { const c = fitted(await loadImage(url), BIG); if (where === "A") setOriginal(c, ""); else { own = c; sync(); soon(); } }
  catch { $("note").textContent = "This browser can't open that file as a picture. Try a JPEG or PNG."; }
  finally { URL.revokeObjectURL(url); }
}

$("photos").innerHTML = PHOTOS.map(([p, n]) => `<button type="button" class="pic" data-p="${p}" aria-label="${n} photo"><img src="demo/${p}.jpg" alt=""></button>`).join("") + '<button type="button" id="pickA">Use mine</button>';
$("presets").innerHTML = PRESETS.map(([n], i) => `<button type="button" data-i="${i}">${n}</button>`).join("") + '<button type="button" id="reset">Undo all</button>';
$("sliders").innerHTML = SLIDERS.map(([k, n, most]) => `<label for="${k}"><span>${n} <b id="${k}V"></b></span><input type="range" id="${k}" min="0" max="${most}"></label>`).join("");
$("switches").innerHTML = SWITCHES.map(([k, n]) => `<button type="button" id="${k}">${n}</button>`).join("");
$("bars").innerHTML = [["Light edits", "resize, re-save, screenshot, small crop", 100, 63], ["Hard edits", "rotation, blur, 60% crop, painted over", 87, 14], ["Nastiest edits", "85% crop, very dark, many at once", 54, 31], ["Edits made by people", "229 pictures", 58, 4]]
  .map(([n, d, a, b]) => `<div><h3>${n} <span>${d}</span></h3>${[["samepic", a, " us"], ["ImageHash", b, ""]].map(([t, v, c]) => `<div class="bar${c}">${t}<div><i style="width:${v * .86}%"></i><b>${v}%</b></div></div>`).join("")}</div>`).join("");

$("photos").onclick = async ev => {
  const b = ev.target.closest("button"); if (!b) return;
  if (b.id === "pickA") { target = "A"; $("file").click(); } else setOriginal(fitted(await loadImage(`demo/${b.dataset.p}.jpg`), BIG), b.dataset.p);
};
$("pickB").onclick = () => { target = "B"; $("file").click(); };
$("back").onclick = () => { own = null; sync(); soon(); };
$("file").onchange = ev => { take(ev.target.files[0], target); ev.target.value = ""; };
$("tools").onsubmit = ev => ev.preventDefault();
$("tools").onclick = ev => {
  const b = ev.target.closest("button"); if (!b) return;
  if (b.id === "reset") edit = { ...NONE }; else if (b.dataset.i) edit = { ...NONE, ...PRESETS[b.dataset.i][1] }; else edit[b.id] = !edit[b.id];
  sync(); soon();
};
$("sliders").oninput = ev => { edit[ev.target.id] = +ev.target.value; sync(); soon(); };
$("wipe").oninput = lay;
for (const k of ["A", "B"]) {
  const d = $("drop" + k);
  d.ondragover = ev => { ev.preventDefault(); d.classList.add("drag"); }; d.ondragleave = () => d.classList.remove("drag");
  d.ondrop = ev => { ev.preventDefault(); ev.stopPropagation(); d.classList.remove("drag"); take(ev.dataTransfer.files[0], k); };
}
document.ondragover = ev => ev.preventDefault();
document.ondrop = ev => { ev.preventDefault(); take(ev.dataTransfer.files[0], "B"); };
document.onpaste = ev => { const f = [...ev.clipboardData.files][0]; if (f) take(f, "B"); };
$("copy").onclick = async ev => { const b = ev.currentTarget; try { await navigator.clipboard.writeText("pip install samepic"); b.textContent = "Copied"; } catch { b.textContent = "Press and hold the text to copy"; } setTimeout(() => b.textContent = "Copy install line", 1600); };

(async () => {
  sync();
  setOriginal(fitted(await loadImage("demo/cat.jpg"), BIG), "cat");
  try {
    const get = async n => { const r = await fetch("demo/" + n); if (!r.ok) throw Error(n); return r.arrayBuffer(); };
    const [code, numbers] = await Promise.all([get("samepic.wasm"), get("weights.bin")]), e = (await WebAssembly.instantiate(code, {})).instance.exports;
    e._initialize(); if (numbers.byteLength !== e.weights_size()) throw Error("weights");
    new Uint8Array(e.memory.buffer).set(new Uint8Array(numbers), e.weights_at()); engine = e; give(0, original); soon();
  } catch { $("word").textContent = "Not available"; $("why").textContent = "The engine did not load. Reload the page, or try a newer browser."; }
})();
}
