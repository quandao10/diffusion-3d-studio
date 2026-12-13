import { SplatViewer, loadPly, replicate, composeUrls } from "./splat.js";
import { LineChart, BarChart } from "./charts.js";

const $ = (s) => document.querySelector(s);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const DATA = "data/results";
const MULTS = [1, 2, 4, 8, 16];
const GRAD_KEYS = [["xyz", "position"], ["features_dc", "colour"], ["opacity", "opacity"], ["scaling", "scale"], ["rotation", "rotation"]];

const st = { mode: "create", target: null, lastTargetId: null, galleryTick: 0, live: false, cfg: {}, runs: [], mine: [], sel: null, base: null, mult: 1, metrics: [], jobId: null, lastSnapStep: -1, polling: false };
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const runPath = (r) => r.rel || `${DATA}/${r.name}`;
const LS = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage off */ } } };
const hex = (n) => Array.from(crypto.getRandomValues(new Uint8Array(n)), (b) => b.toString(16).padStart(2, "0")).join("");
function playerId() { let p = LS.get("studio.player"); if (!p) { p = hex(16); LS.set("studio.player", p); } return p; }
const nick = () => LS.get("studio.nick") || "";

// ------------------------------------------------------------------ sound effects (WebAudio, synthesised: no audio files to load)
const sfx = (() => {
  let ctx = null, muted = LS.get("studio.mute") === "1";
  const tone = (f, at, dur, type = "sine", gain = 0.07) => {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type; o.frequency.value = f;
    g.gain.setValueAtTime(0, ctx.currentTime + at);
    g.gain.linearRampToValueAtTime(gain, ctx.currentTime + at + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + at + dur);
    o.connect(g).connect(ctx.destination); o.start(ctx.currentTime + at); o.stop(ctx.currentTime + at + dur + 0.02);
  };
  const noise = (dur, gain = 0.12) => {
    const b = ctx.createBuffer(1, Math.floor(ctx.sampleRate * dur), ctx.sampleRate), d = b.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / d.length, 3);
    const s = ctx.createBufferSource(), g = ctx.createGain(), f = ctx.createBiquadFilter();
    f.type = "highpass"; f.frequency.value = 1800; g.gain.value = gain;
    s.buffer = b; s.connect(f).connect(g).connect(ctx.destination); s.start();
  };
  const SOUNDS = {
    click: () => tone(880, 0, 0.05, "triangle", 0.03),
    start: () => { tone(392, 0, 0.12); tone(523, 0.1, 0.18); },
    done: () => { tone(523, 0, 0.12); tone(659, 0.1, 0.12); tone(784, 0.2, 0.25); },
    shutter: () => { noise(0.09); tone(1400, 0.05, 0.04, "square", 0.02); },
    win: () => [523, 659, 784, 1047].forEach((f, i) => tone(f, i * 0.11, 0.3, "triangle", 0.08)),
    loss: () => { tone(392, 0, 0.22, "sawtooth", 0.035); tone(311, 0.2, 0.4, "sawtooth", 0.035); },
  };
  return {
    get muted() { return muted; },
    toggle() { muted = !muted; LS.set("studio.mute", muted ? "1" : "0"); return muted; },
    play(name) {
      if (muted) return;
      try { ctx ||= new (window.AudioContext || window.webkitAudioContext)(); if (ctx.state === "suspended") ctx.resume(); SOUNDS[name]?.(); } catch { /* no audio */ }
    },
  };
})();

// ------------------------------------------------------------------ playtest mode (?playtest=SUBJECT): event log for the user study
const PT = (() => {
  const id = new URLSearchParams(location.search).get("playtest");
  if (!id || !/^[A-Za-z0-9_-]{1,32}$/.test(id)) return { on: false, log() {} };
  const session = hex(8), t0 = performance.now(), buf = [];
  const log = (type, data = {}) => buf.push({ t: +((performance.now() - t0) / 1000).toFixed(2), type, data });
  const flush = (beacon) => {
    if (!buf.length) return;
    const body = JSON.stringify({ subject: id, session, events: buf.splice(0, 200) });
    if (beacon && navigator.sendBeacon) navigator.sendBeacon("api/telemetry", new Blob([body], { type: "application/json" }));
    else fetch("api/telemetry", { method: "POST", headers: { "Content-Type": "application/json" }, body }).catch(() => {});
  };
  setInterval(() => flush(false), 5000);
  addEventListener("pagehide", () => flush(true));
  return { on: true, id, session, log, flush };
})();
if (PT.on) {
  PT.log("start", { w: innerWidth, h: innerHeight, ua: navigator.userAgent.slice(0, 120) });
  document.addEventListener("click", (e) => {
    const el = e.target.closest("button, a, select, input, textarea, canvas, .run, label");
    if (el) PT.log("click", { id: el.id || null, cls: (el.className || "").toString().slice(0, 40), text: (el.textContent || "").trim().slice(0, 40), disabled: !!el.disabled });
  }, true);
  document.addEventListener("change", (e) => PT.log("control", { id: e.target.id, value: String(e.target.value).slice(0, 40) }), true);
  addEventListener("error", (e) => PT.log("js_error", { msg: String(e.message).slice(0, 200) }));
  addEventListener("unhandledrejection", (e) => PT.log("js_error", { msg: String(e.reason).slice(0, 200) }));
  let lastWheel = 0;
  addEventListener("wheel", () => { if (performance.now() - lastWheel > 2000) { lastWheel = performance.now(); PT.log("zoom"); } }, { passive: true });
}

// ------------------------------------------------------------------ viewer
let stats = {};
const viewer = new SplatViewer($("#gl"), {
  onStats: (s) => {
    stats = s;
    if (PT.on && performance.now() - (st.ptFps || 0) > 5000) { st.ptFps = performance.now(); PT.log("fps", { fps: s.fps, gpu: s.gpuMs != null ? +s.gpuMs.toFixed(2) : null, n: s.count, mode: st.round ? "shoot" : st.exhibit ? "exhibit" : "view" }); }
    if (!st.base) return;
    $("#hud").textContent =
      `${s.fps} FPS (rAF)` + (s.gpuMs != null ? `  ·  GPU ${s.gpuMs.toFixed(2)} ms` : "") +
      `\n${s.count.toLocaleString()} Gaussians  ·  ${s.width}×${s.height}` +
      `\nsort ${s.sortMs.toFixed(0)} ms  ·  ${String(s.renderer).replace(/^ANGLE \((.*)\)$/, "$1").slice(0, 46)}` +
      (st.exhibit ? `\nexhibition: ${st.exhibit.k} models · LOD kept ${fmtN(st.exhibit.kept)} of ${fmtN(st.exhibit.of)}` : "");
  },
});
viewer.autoRotate = 20;
$("#rotate").onchange = (e) => (viewer.autoRotate = e.target.checked ? 20 : 0);
$("#scalemod").oninput = (e) => { viewer.scaleMod = +e.target.value; $("#scalev").textContent = (+e.target.value).toFixed(2); };
// Rendering pillar (Beta): studio lighting from per-Gaussian normals, a ground plane with soft shadow, backdrops
const BACKDROPS = {
  dark: { stage: true, theme: { top: [0.17, 0.19, 0.24], bottom: [0.055, 0.062, 0.078], floor: [0.36, 0.39, 0.46] } },
  light: { stage: true, theme: { top: [0.97, 0.97, 0.98], bottom: [0.80, 0.82, 0.86], floor: [0.93, 0.93, 0.95] } },
  white: { stage: false, bg: [1, 1, 1] },
  black: { stage: false, bg: [0.07, 0.08, 0.1] },
};
function setBackdrop(name) {
  const b = BACKDROPS[name] || BACKDROPS.dark;
  $("#backdrop").value = name;
  viewer.stage = b.stage;
  if (b.theme) viewer.theme = b.theme;
  if (b.bg) viewer.bg = b.bg;
}
function setStudioLook(on) { $("#studioLook").checked = on; viewer.lit = on; }
$("#studioLook").onchange = (e) => (viewer.lit = e.target.checked);
$("#backdrop").onchange = (e) => setBackdrop(e.target.value);
$("#lightAz").oninput = $("#lightEl").oninput = () => viewer.setLight(+$("#lightAz").value, +$("#lightEl").value);
// Frame the model: orbit its centre and back off until its bounding sphere fills ~90% of the square photo crop
// (A7: the photo shoot opened too close and "reset view" returned to that close-up).
function fitView(g = st.base, az = st.sel?.front_azimuth || 0) {
  if (!g?.count || st.exhibit) return;
  const step = Math.max(1, Math.floor(g.count / 20000)), pts = [];
  for (let i = 0; i < g.count; i += step) if (g.col[4 * i + 3] > 76) pts.push(i);   // opacity > 0.3
  if (pts.length < 10) return;
  const axis = (a) => { const v = pts.map((i) => g.pos[3 * i + a]).sort((x, y) => x - y); return (v[Math.floor(v.length * 0.02)] + v[Math.floor(v.length * 0.98)]) / 2; };
  const c = [axis(0), axis(1), axis(2)];
  const d = pts.map((i) => Math.hypot(g.pos[3 * i] - c[0], g.pos[3 * i + 1] - c[1], g.pos[3 * i + 2] - c[2])).sort((x, y) => x - y);
  const R = d[Math.floor(d.length * 0.97)];
  viewer.target = c;
  Object.assign(viewer.cam, { az, el: 15, r: Math.max(0.8, Math.min(6, (R / Math.sin((viewer.cam.fovy * Math.PI) / 360)) * 1.1)) });
}
$("#reset").onclick = () => (st.exhibit ? Object.assign(viewer.cam, { az: 0, el: st.exhibit.k > 4 ? 32 : 14, r: exhibitRadius(st.exhibit.k) }) : fitView());
$("#resscale").onchange = (e) => viewer.setResolutionScale(+e.target.value);
$("#rmode").onchange = (e) => (viewer.mode = +e.target.value);
$("#shot").onclick = () => {
  const a = document.createElement("a");
  a.href = viewer.screenshot();
  a.download = `${(st.sel?.prompt || "studio").replace(/[^a-z0-9]+/gi, "_").slice(0, 40)}.png`;
  a.click();
};

// ------------------------------------------------------------------ charts
const cLoss = new LineChart($("#c-loss"), { logY: true });
const cGrad = new LineChart($("#c-grad"), { logY: true });
const cN = new LineChart($("#c-n"));
const cBres = new BarChart($("#c-bres"));
const cBn = new BarChart($("#c-bn"));
$("#l-grad").innerHTML = GRAD_KEYS.map(([, n], i) => `<span><i style="background:var(--series-${i + 1})"></i>${n}</span>`).join("");

function drawMetrics() {
  const m = st.metrics;
  cLoss.set([{ name: "SDS loss", color: css("--series-1"), data: m.map((r) => [r.step, r.sds_loss]) }]);
  cGrad.set(GRAD_KEYS.map(([k, n], i) => ({ name: n, color: css(`--series-${i + 1}`), data: m.filter((_, j) => j % 2 === 0).map((r) => [r.step, r.grad_norm[k]]) })));
  cN.set([{ name: "Gaussians", color: css("--series-3"), data: m.map((r) => [r.step, r.num_gaussians]) }]);
}

// ------------------------------------------------------------------ runs
async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${await r.text()}`);
  return r.json();
}

async function loadRuns() {
  const gallery = st.live ? await fetchJSON("api/runs") : await fetchJSON("data/runs.json").catch(() => []);
  st.runs = [...st.mine, ...gallery.filter((g) => !st.mine.some((m) => m.name === g.name))];
  const el = $("#runs");
  if (!st.runs.length) { el.innerHTML = `<p class="dim">no runs yet</p>`; return; }
  el.innerHTML = "";
  for (const r of st.runs) {
    const b = document.createElement("button");
    b.className = "run" + (r.name === st.sel?.name ? " sel" : "");
    b.dataset.name = r.name;
    b.innerHTML = `<img alt="" src="${runPath(r)}/views/view_000.png"><div><b title="${esc(r.prompt)}">${r.mine ? "★ " : ""}${esc(r.prompt)}</b><i class="tag ${r.community ? "comm" : "ex"}">${r.mine ? "yours" : r.community ? "community" : "example"}</i>
      <span>${esc((r.guidance || "sds").toUpperCase())} · seed ${esc(r.seed)} · ${esc(r.iters)} it · ${esc(r.train_s)}s · ${(r.num_gaussians_final / 1000).toFixed(1)}k G</span></div>`;
    b.onclick = () => selectRun(r.name);
    if (st.cfg.admin && st.live && r.community) {
      const h = document.createElement("button");
      h.className = "ghost hidebtn"; h.textContent = "hide"; h.title = "owner: remove from the public gallery";
      h.onclick = async (e) => { e.stopPropagation(); if (!confirm(`Hide “${r.prompt}” from the gallery?`)) return; await postJSON(`api/runs/${encodeURIComponent(r.name)}/hide`, {}); loadRuns(); };
      b.querySelector("div b")?.after(h);
    }
    el.appendChild(b);
  }
}

async function selectRun(name) {
  const r = st.runs.find((x) => x.name === name);
  if (!r) return;
  st.sel = r;
  const P = runPath(r);
  leaveExhibit();
  document.querySelectorAll(".run").forEach((b) => b.classList.toggle("sel", b.dataset.name === name));
  $("#viewname").textContent = `· “${r.prompt}”`;
  $("#hud").textContent = "loading model…";
  let g;
  try {
    g = await loadPly(`${P}/${r.ply}`);
  } catch (e) {
    if (st.sel === r) $("#hud").textContent = "could not load this model (it may have been removed)";
    return;
  }
  if (st.sel !== r) return;   // another model was picked while this one loaded
  st.base = g;
  $("#dlply").href = `${P}/${r.ply}`; $("#dlply").hidden = false;
  showForming(null);
  setMult(st.mult);
  fitView(st.base, r.front_azimuth || 0);  // MVDream objects face azimuth 90
  // training curves
  const txt = await fetch(`${P}/metrics.jsonl`).then((x) => x.text()).catch(() => "");
  st.metrics = txt.split("\n").filter(Boolean).map((l) => JSON.parse(l));
  drawMetrics();
  // snapshot scrubber
  const steps = [0];
  for (let s = 25; s <= r.iters; s += 25) steps.push(s);
  const frames = [...steps.map((s) => `step_${String(s).padStart(4, "0")}`), "final"];
  $("#scrubwrap").hidden = false;
  const sc = $("#scrub");
  sc.max = frames.length - 1; sc.value = frames.length - 1;
  sc.oninput = () => { setSnap(`${P}/progress/${frames[sc.value]}.png`); $("#scrubv").textContent = frames[sc.value].replace("_", " "); };
  sc.oninput();
  await loadBench(r);
}

// swap the snapshot strip only once the new image has loaded (A7: a broken-image icon showed right after Generate)
function setSnap(url, onload) {
  const im = new Image();
  im.onload = () => { $("#snap").src = url; $("#snap").hidden = false; onload?.(url); };
  im.src = url;
}

// While a job trains, the main viewer shows the model forming (front / side / back / side) instead of the previous model
function showForming(state, { url, msg } = {}) {
  const f = $("#forming");
  if (!state) { f.hidden = true; return; }
  f.hidden = false;
  f.className = `forming ${state}`;
  if (url) f.querySelectorAll(".fv").forEach((v) => (v.style.backgroundImage = `url("${url}")`));
  if (!url && state === "waiting") f.querySelectorAll(".fv").forEach((v) => (v.style.backgroundImage = ""));
  if (msg != null) $("#formingMsg").textContent = msg;
}

async function loadBench(r) {
  let url = r?.has_benchmark ? `${runPath(r)}/benchmark.csv` : "data/evidence/performance.csv";
  const txt = await fetch(url).then((x) => (x.ok ? x.text() : "")).catch(() => "");
  const [head, ...lines] = txt.trim().split(/\r?\n/);
  if (!head) return showBench([]);
  const keys = head.split(",");
  showBench(lines.map((l) => { const v = l.split(","); return Object.fromEntries(keys.map((k, i) => [k, k === "notes" ? v.slice(i).join(",") : v[i]])); }));
}

function showBench(rows) {
  const tb = $("#t-bench tbody");
  tb.innerHTML = rows.map((r) => `<tr><td>${r.setting}</td><td>${r.resolution}</td><td>${(+r.gaussians).toLocaleString()}</td><td>${(+r.fps).toFixed(1)}</td><td>${(+r.peak_vram_mb).toFixed(0)}</td><td class="dim">${esc(String(r.notes ?? "").split(";").pop().trim())}</td></tr>`).join("");
  const tip = (r) => `${r.setting} ${r.resolution}px, ${(+r.gaussians).toLocaleString()} G\n${(+r.fps).toFixed(1)} FPS, ${(+r.peak_vram_mb).toFixed(0)} MB peak`;
  cBres.set(rows.filter((r) => r.setting === "resolution").map((r) => ({ label: `${r.resolution}²`, value: +r.fps, tip: tip(r) })));
  cBn.set(rows.filter((r) => r.setting === "gaussians").map((r) => ({ label: fmtN(+r.gaussians), value: +r.fps, tip: tip(r) })));
}
const fmtN = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(n));

// ------------------------------------------------------------------ browser stress test
function setMult(k) {
  st.mult = k;
  document.querySelectorAll("#mults button").forEach((b) => b.classList.toggle("on", +b.dataset.k === k));
  if (st.base) viewer.setGaussians(replicate(st.base, k));
}
$("#mults").innerHTML = MULTS.map((k) => `<button data-k="${k}">×${k}</button>`).join("");
document.querySelectorAll("#mults button").forEach((b) => (b.onclick = () => setMult(+b.dataset.k)));

async function sweep() {
  if (!st.base) return;
  const tb = $("#t-web tbody");
  tb.innerHTML = "";
  for (const k of MULTS) {
    setMult(k);
    await sleep(1000); // first sort + warm-up
    const fps = [], gpu = [], sort = [];
    for (let i = 0; i < 5; i++) { await sleep(400); fps.push(stats.fps); if (stats.gpuMs != null) gpu.push(stats.gpuMs); sort.push(stats.sortMs); }
    const med = (a) => (a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : null);
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>×${k}</td><td>${stats.count.toLocaleString()}</td><td>${stats.width}×${stats.height}</td><td>${med(fps)}</td><td>${med(gpu)?.toFixed(2) ?? "n/a"}</td><td>${med(sort).toFixed(0)}</td>`;
    tb.appendChild(tr);
  }
  setMult(1);
}
$("#sweep").onclick = sweep;

// ------------------------------------------------------------------ server jobs (queued; one GPU job at a time)
// One job per browser session: a random id kept in sessionStorage (new tab/visit = new session).
function sessionId() {
  try {
    let s = sessionStorage.getItem("studio.session");
    if (!s) { s = Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""); sessionStorage.setItem("studio.session", s); }
    return s;
  } catch { return (st._sid ||= Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("")); }
}
// A session may have one job queued or running; the button unlocks again when it finishes.
const goLabel = () => (st.mode === "challenge" ? "Generate my 3D model" : "Generate 3D on GPU");
function lockGenerate() {
  if (st.polling) { $("#go").disabled = true; $("#go").textContent = "Your model is being made…"; }
  else { $("#go").disabled = false; if (/being made/.test($("#go").textContent)) $("#go").textContent = goLabel(); checkTaboo(); }
}

async function generate() {
  const cfg = $("#cfg").value.trim();
  const body = { prompt: $("#prompt").value.trim(), seed: +$("#seed").value, iters: +$("#iters").value,
                 guidance: $("#guidance").value, guidance_scale: cfg === "" ? null : +cfg };
  if (!body.prompt) return showError(new Error("Type a prompt first."));
  if (st.mode === "challenge") {
    if (tabooHits(body.prompt).length) return checkTaboo();
    body.target = st.target.id;
  }
  if (st.round && !(await leaveRound("start a new model"))) return;
  try {
    const r = await postJSON("api/generate", body, { "X-Studio-Session": sessionId() });
    startJob(r.id);
  } catch (e) {
    showError(e);
  }
}
$("#go").onclick = generate;

async function bench() {
  if (!st.sel) return alert("select a run first");
  try {
    const r = await postJSON("api/benchmark", { name: st.sel.name, quick: false });
    showBench([]);
    startJob(r.id);
  } catch (e) { showError(e); }
}
$("#bench").onclick = bench;

$("#stop").onclick = async () => {
  if (!st.jobId || !confirm("Stop this job and release the GPU?")) return;
  $("#stop").disabled = true;
  try { await postJSON(`api/jobs/${st.jobId}/cancel`, {}, { "X-Studio-Session": sessionId() }); }
  catch (e) { alert(e.message); }
  finally { $("#stop").disabled = false; }
};

async function postJSON(url, body, headers = {}) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", "X-Studio-Player": playerId(), ...headers }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || `${r.status}`);
  return d;
}

function showError(e) {
  PT.log("ui_error", { msg: String(e.message).slice(0, 200) });
  $("#jobbox").hidden = false;
  const b = $("#jobstatus");
  b.textContent = "not started"; b.className = "badge failed";
  $("#jobname").textContent = "";
  $("#k-step").textContent = "–";
  $("#joberr").hidden = false; $("#joberr").className = "err";
  $("#joberr").textContent = e.message;
}

function startJob(id) {
  PT.log("job_submit", { id, mode: st.mode, target: st.target?.id, prompt: $("#prompt").value.slice(0, 120) });
  sfx.play("start");
  st.jobId = id; st.metrics = []; st.lastSnapStep = -1; drawMetrics();
  // reset the job box so values from the previous job are never shown for the new one
  for (const k of ["eta", "step", "elapsed", "loss", "t", "res", "n", "vram", "gxyz"]) $(`#k-${k}`).textContent = "–";
  $("#jobbar").style.width = "0%";
  $("#jobstatus").textContent = "submitted"; $("#jobstatus").className = "badge starting";
  $("#log").textContent = "";
  $("#joberr").hidden = true;
  $("#snap").hidden = true; $("#scrubwrap").hidden = true;   // no broken-image icon until the first snapshot exists
  showForming("waiting", { msg: "Your job is starting…" });
  try { sessionStorage.setItem("studio.job", id); } catch { /* storage unavailable */ }
  poll();
}

async function poll() {
  if (st.polling || !st.jobId) return;
  st.polling = true;
  try {
    for (;;) {
      let j;
      try { j = await fetchJSON(`api/jobs/${st.jobId}`); }
      catch (e) {
        if (/: 404/.test(e.message)) {  // the server restarted and forgot this job: tell the user instead of spinning forever
          try { sessionStorage.removeItem("studio.job"); } catch {}
          showError(new Error("The server restarted and this job was lost. Please start it again."));
          break;
        }
        await sleep(3000);  // transient network error: keep trying
        continue;
      }
      const active = j.status === "queued" || j.status === "running";
      if (!active) $("#stop").hidden = true;
      lockGenerate();
      $("#bench").disabled = active || !st.cfg.admin;
      $("#log").textContent = j.log.join("\n");
      $("#log").scrollTop = 1e9;
      if (j.kind === "generate") await updateGen(j);
      else if (j.rows) { showBench(j.rows); $("#jobbox").hidden = false; $("#jobstatus").textContent = active ? "benchmark" : "bench done"; }
      if (!active) {
        try { sessionStorage.removeItem("studio.job"); } catch {}
        if (j.kind === "generate" && j.status === "done" && j.run) {
          if (!st.mine.some((r) => r.name === j.run.name)) st.mine.unshift({ ...j.run, mine: true });
          await loadRuns(); await selectRun(j.run.name);
        }
        if (j.kind === "generate") showResult(j);
        if (j.kind === "benchmark" && j.status === "done") { await loadRuns(); st.sel = st.runs.find((r) => r.name === j.name); await loadBench(st.sel); }
        break;
      }
      await sleep(1000);
    }
  } finally { st.polling = false; lockGenerate(); }
}

async function updateGen(j) {
  const p = j.progress;
  $("#jobbox").hidden = false;
  $("#jobname").textContent = j.prompt ? `“${j.prompt}”` : j.name;
  let status = j.status === "queued" ? (j.waiting_for_gpu ? "queued" : "starting") : p?.status || (j.status === "running" ? "starting" : j.status);
  if (j.status === "failed") status = "failed";
  const b = $("#jobstatus");
  b.textContent = status.replace(/_/g, " "); b.className = "badge " + status;
  $("#stop").hidden = !(j.status === "queued" || j.status === "running");
  $("#k-eta").textContent = j.eta_finish_s != null ? `≈ ${clock(j.eta_finish_s)} (${mins(j.eta_finish_s)})` : (j.status === "done" ? "finished" : "–");
  if (j.status === "cancelled") {
    $("#joberr").hidden = false; $("#joberr").className = "info";
    $("#joberr").textContent = "Stopped - the GPU was released. You can start a new job.";
    showForming("stopped", { msg: `Stopped${p ? ` at step ${p.step} of ${p.iters}` : ""}. Write a prompt and start again, or pick a model from the gallery.` });
    return;
  }
  if (j.status === "queued") {
    $("#jobbar").style.width = "0%";
    $("#k-step").textContent = j.waiting_for_gpu ? `#${j.position} in queue` : "starting…";
    showForming("waiting", { msg: j.waiting_for_gpu ? `Waiting for a free GPU: you are #${j.position} in line.` : "Starting on a free GPU…" });
    $("#k-elapsed").textContent = `waiting ${j.wait_s.toFixed(0)} s`;
    $("#joberr").hidden = false;
    $("#joberr").className = "info";
    $("#joberr").textContent = j.waiting_for_gpu
      ? `The GPU is busy with another visitor's job. You are #${j.position} in line (about ${j.position} min) - your job starts automatically, keep this page open.`
      : `Starting on a free GPU…`;
    return;
  }
  $("#joberr").className = "err";
  if (j.status === "running") $("#joberr").hidden = true;
  $("#jobname").textContent = (j.prompt ? `“${j.prompt}”` : j.name) + (j.gpu != null ? ` · ${String(j.gpu).replace(":", " GPU ")}` : "");
  if (j.status === "failed") {
    $("#joberr").hidden = false; $("#joberr").textContent = j.error || "The job failed - see the log below.";
    showForming("stopped", { msg: "Something went wrong on the GPU server. Please try again." });
  }
  if (!p) { if (j.status === "running") showForming("waiting", { msg: "Loading the diffusion model on the GPU…" }); return; }
  $("#jobbar").style.width = `${(100 * p.step) / p.iters}%`;
  $("#k-step").textContent = `${p.step} / ${p.iters}`;
  $("#k-elapsed").textContent = `${j.elapsed_s.toFixed(0)} s`;
  $("#k-loss").textContent = p.sds_loss?.toFixed(2) ?? "–";
  $("#k-t").textContent = p.timestep ?? "–";
  $("#k-res").textContent = p.render_res ? `${p.render_res}²` : "–";
  $("#k-n").textContent = p.num_gaussians?.toLocaleString() ?? "–";
  $("#k-vram").textContent = `${(p.peak_vram_mb / 1024).toFixed(2)} GB`;
  $("#k-gxyz").textContent = p.grad_norm ? p.grad_norm.xyz.toExponential(2) : "–";
  const more = await fetchJSON(`api/jobs/${j.id}/metrics?since=${st.metrics.length}`).catch(() => []);
  if (more.length) { st.metrics.push(...more); drawMetrics(); }
  const left = j.eta_finish_s != null ? ` · about ${mins(j.eta_finish_s)} left` : "";
  if (j.status === "running") $("#viewname").textContent = `· forming “${j.prompt}”`;
  if (j.status === "running") showForming("training", { msg: p.status === "training" ? `Your model is forming · step ${p.step} of ${p.iters}${left}` : `Almost done: ${String(p.status).replace(/_/g, " ")}…` });
  if (p.step !== st.lastSnapStep && (p.step % 25 === 0 || p.status !== "training")) {
    st.lastSnapStep = p.step;
    const url = `${j.rel}/progress/latest.png?v=${p.step}-${p.status}`;
    setSnap(url, (u) => { if (st.jobId === j.id && j.status === "running") showForming("training", { url: u }); });
    $("#scrubv").textContent = `live · step ${p.step}`;
  }
}

// ETA = measured seconds/step x steps + measured overhead for the chosen method (server-side model)
function runSeconds(method, iters) {
  const m = st.cfg.eta_model?.[method] || [0.1, 25];
  return m[1] + m[0] * iters;
}
const clock = (sec) => new Date(Date.now() + sec * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const mins = (sec) => (sec < 90 ? `${Math.max(1, Math.round(sec))} s` : `${(sec / 60).toFixed(1)} min`);

// Before submitting: tell the visitor whether their job would start now or wait behind others, and when it would finish.
function showQueueHint(q = st.lastQ) {
  if (!q) return;
  st.lastQ = q;
  const h = $("#queuehint"), go = $("#go");
  if (st.polling) { h.hidden = true; return; }  // the visitor's own job box shows their position instead
  const free = q.capacity - q.running;  // job slots open right now = GPUs with room for a job
  const method = $("#guidance").value, iters = Math.max(50, Math.round((+$("#iters").value || 500) / 50) * 50);
  const run = runSeconds(method, iters), wait = q.new_job_start_s;
  const eta = wait == null ? "" : st.mode === "challenge" ? ` Your model would be ready at about ${clock(wait + run)} (in ~${mins(wait + run)}).`
    : ` ETA: finishes ≈ ${clock(wait + run)} (in ~${mins(wait + run)}; ${method.toUpperCase()}, ${iters} steps).`;
  h.hidden = false;
  if (free > 0 && q.queued === 0) {
    h.className = "qhint free";
    h.textContent = `● ${free} GPU${free > 1 ? "s" : ""} free - your job starts right away.${eta}`;
    if (!go.disabled) go.textContent = goLabel();
  } else {
    const pos = q.queued + 1;
    const rounds = Math.ceil(pos / Math.max(1, q.capacity));
    h.className = "qhint busy";
    h.textContent = q.capacity
      ? `● All ${q.capacity} available GPU${q.capacity > 1 ? "s are" : " is"} busy, ${q.queued} waiting - yours would be #${pos} in line, starting in ~${mins(wait ?? rounds * 70)}.${eta}`
      : `● No GPU is free on the server right now - yours would be #${pos} in line and starts as soon as a GPU frees up.`;
    if (!go.disabled) go.textContent = `Join queue (#${pos})`;
  }
}

async function pollQueue() {
  for (;;) {
    try {
      const q = await fetchJSON("api/queue");
      $("#queue").textContent = `max jobs now: ${q.capacity} · running ${q.running} · free GPUs ${q.gpus_idle} · waiting ${q.queued}`;
      showQueueHint(q);
      if (!$("#menu").hidden) menuStatus();
    } catch { /* ignore */ }
    await sleep(3000);
    if (++st.galleryTick % 10 === 0 && !st.polling) loadRuns().catch(() => {});  // pick up new community models (~30 s)
  }
}

// Every lab server and its GPUs: green = can take a job now, blue = running a studio job, grey = not enough free memory.
function renderServers(s) {
  const el = $("#servers");
  if (!el || !s.servers) return;
  const gb = (mb) => Math.round(mb / 1024);
  const where = (k) => k.replace(":", " GPU ");
  const head = `Lab GPU servers · a job needs ${gb(s.need_mb)} GB free` + (s.best ? ` · next job → <b>${where(s.best)}</b>` : " · all full, jobs wait");
  const rows = s.servers.map((h) => {
    if (!h.online) return `<div class="srv"><span class="srvname">${h.host}</span><span class="srvinfo">offline</span></div>`;
    const cells = h.gpus.map((g) => {
      const kind = g.ours ? "ours" : g.usable ? "ok" : "full";
      const what = g.ours ? "running a studio job" : g.usable ? "can take a job" : "not enough free memory";
      return `<span class="cell ${kind}" title="${h.host} GPU ${g.index}: ${gb(g.free_mb)} of ${gb(g.total_mb)} GB free, ${g.util}% busy, ${what}"></span>`;
    }).join("");
    const free = h.gpus.filter((g) => g.usable).length;
    return `<div class="srv"><span class="srvname">${h.host}</span>${cells}<span class="srvinfo">${free}/${h.gpus.length} free · ${h.name}</span></div>`;
  }).join("");
  const legend = `<div class="srvlegend"><span class="cell ok"></span>can take a job <span class="cell ours"></span>studio job <span class="cell full"></span>full</div>`;
  el.innerHTML = `<div class="srvhead">${head}</div>${rows}${legend}`;
  el.hidden = false;
}

async function pollSystem() {
  for (;;) {
    try {
      const s = await fetchJSON("api/system");
      $("#gpu").textContent = `${s.host} · ${s.gpus_total} GPUs · ${s.gpus_idle} free`;
      renderServers(s);
    } catch { /* ignore */ }
    await sleep(5000);
  }
}

// ------------------------------------------------------------------ guidance comparison (evidence CSVs)
const VERDICT = { sds: "blotchy, Janus corgi", csd: "noisy", nfsd: "natural colours, blurry", ism: "no Janus, off colours", mvdream: "best: coherent, sharp" };
async function csvRows(url) {
  const t = await fetch(url).then((r) => (r.ok ? r.text() : "")).catch(() => "");
  const [head, ...lines] = t.trim().split(/\r?\n/);
  if (!head) return [];
  const k = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [k[i], v])));
}
const avg = (rows, key) => rows.reduce((a, r) => a + +r[key], 0) / rows.length;
async function loadComparison() {
  const rows = await csvRows("data/evidence/guidance_comparison.csv");
  if (!rows.length) return;
  $("#t-algo tbody").innerHTML = ["sds", "csd", "nfsd", "ism", "mvdream"].map((m) => {
    const r = rows.filter((x) => x.method === m);
    if (!r.length) return "";
    return `<tr class="${m === "mvdream" ? "best" : ""}"><td>${m.toUpperCase()}</td><td>${avg(r, "clip_score").toFixed(2)}</td><td>${avg(r, "train_s").toFixed(0)} s</td><td>${avg(r, "total_s").toFixed(0)} s</td><td>${(Math.max(...r.map((x) => +x.peak_vram_mb)) / 1024).toFixed(1)} GB</td><td>${VERDICT[m]}</td></tr>`;
  }).join("");
  const steps = [[300, "_it300", "clean, softer"], [500, "", "sharpest (default, cap)"], [800, "_it800", "over-saturated"], [1200, "_it1200", "blown out"]];
  const out = [];
  for (const [n, suf, v] of steps) {
    const r = suf ? await csvRows(`data/evidence/guidance_comparison${suf}.csv`) : rows.filter((x) => x.method === "mvdream");
    if (r.length) out.push(`<tr class="${n === 500 ? "best" : ""}"><td>${n}</td><td>${avg(r, "clip_score").toFixed(2)}</td><td>${avg(r, "total_s").toFixed(0)} s</td><td>${v}</td></tr>`);
  }
  $("#t-steps tbody").innerHTML = out.join("");
}

// ------------------------------------------------------------------ game loop: START (menu) -> ACTIVE (studio) -> END (result)
// points / wins / rounds come from the server (rounds are scored there); the streak is kept in the browser
const loadStats = () => { const z = { rounds: 0, wins: 0, streak: 0, points: 0 }; try { return { ...z, ...JSON.parse(LS.get("studio.stats")) }; } catch { return z; } };
function saveStats(s) { LS.set("studio.stats", JSON.stringify(s)); showScore(); }
function showScore() {
  const s = loadStats();
  $("#score").hidden = !s.rounds;
  $("#score").textContent = `🎯 ${s.points} pts · ${s.wins}/${s.rounds} wins · streak ${s.streak}`;
  $("#ch-round").textContent = `round ${s.rounds + 1} · ${s.wins} win${s.wins === 1 ? "" : "s"}`;
}

// Leaving an open round (menu, Esc, new job) asks first and scores it with everything taken so far (A7, playtest item 3)
async function leaveRound(why = "leave") {
  const r = st.round;
  if (!r) return true;
  const n = r.photos.length;
  if (!confirm(`Finish this Challenge round before you ${why}?\n\nThe judge will score ${n ? `your ${n} photo${n > 1 ? "s" : ""} (or the automatic preview, if that was better)` : "the automatic preview"}.\n\nCancel = stay in the photo shoot.`)) return false;
  try { await endRound(r.photos); } catch (e) { alert(`Could not score the round: ${e.message}`); return false; }
  return true;
}

async function showMenu() {
  if (st.round) { await leaveRound("go to the menu"); return; }   // the verdict opens first; its "Main menu" button leads on
  PT.log("screen", { name: "menu" });
  $("#result").hidden = true;
  $("#menu").hidden = false;
  menuStatus();
}
function menuStatus() {
  const q = st.lastQ;
  const free = q ? q.capacity - q.running : 0;
  $("#menuStatus").textContent = !st.live ? "" : !q ? "● connecting to the GPU server…"
    : free > 0 ? `● ${free} GPU${free === 1 ? "" : "s"} free · ${q.queued} waiting · about ${mins(runSeconds(st.cfg.default_guidance || "sds", 500))} per model`
    : `● All GPUs are busy right now (${q.running} studio job${q.running === 1 ? "" : "s"}, ${q.queued} waiting). You can still play: your job waits in the queue and starts on the next free GPU.`;
}

function enterMode(m) {
  $("#menu").hidden = true;
  PT.log("screen", { name: m });
  sfx.play("click");
  if (m === "board") { showBoard(); return; }
  if (m === "gallery") { m = "create"; setTimeout(() => { $("#runs").scrollIntoView({ behavior: "smooth", block: "center" }); studio.flash("#runs"); }, 50); }
  if (m === "how") { setTimeout(() => $(".algo").scrollIntoView({ behavior: "smooth" }), 50); return; }
  if (m === "exhibit") { showExhibit(); setTimeout(() => $(".viewer").scrollIntoView({ behavior: "smooth", block: "start" }), 50); return; }
  st.mode = m; st.played = true;
  document.body.classList.toggle("ch-mode", m === "challenge");
  if (!st.polling) $("#go").textContent = goLabel();
  showQueueHint();
  $("#modechip").textContent = m === "challenge" ? "🎯 Challenge" : "▶ Create";
  $("#challengeBox").hidden = m !== "challenge";
  $("#genTitle").textContent = m === "challenge" ? "Challenge: describe it, don't name it" : "Generate (text → 3D)";
  if (m === "challenge") { if (!st.target) newTarget(); $("#prompt").value = ""; $("#prompt").placeholder = "Describe the object without saying its name…"; }
  else { $("#prompt").placeholder = "e.g. a ceramic teapot shaped like a pumpkin"; }
  checkTaboo();
  showScore();
  if (m !== "gallery") $("#prompt").focus();
}

function restoreChallenge(j) {
  const t = (st.cfg.challenge || []).find((x) => x.id === j.target);
  if (!t) return;
  st.mode = "challenge"; st.played = true;
  document.body.classList.add("ch-mode");
  $("#modechip").textContent = "🎯 Challenge";
  $("#challengeBox").hidden = false;
  $("#genTitle").textContent = "Challenge: describe it, don't name it";
  setTarget(t);
  if (j.prompt) $("#prompt").value = j.prompt;
  countPrompt();
  showScore();
}

function newTarget() {
  const tier = $("#ch-tierSel").value;
  const list = (st.cfg.challenge || []).filter((t) => tier === "any" || t.tier === tier);
  if (!list.length) return;
  let t;
  do { t = list[Math.floor(Math.random() * list.length)]; } while (list.length > 1 && t.id === st.lastTargetId);
  setTarget(t);
  $("#prompt").value = "";
  checkTaboo();
}
function setTarget(t) {
  st.target = t; st.lastTargetId = t.id;
  $("#ch-label").textContent = t.label;
  $("#ch-taboo").innerHTML = t.taboo.map((w) => `<i>${esc(w)}</i>`).join("");
  const m = st.cfg.tiers?.[t.tier]?.mult;
  $("#ch-tier").className = `tier ${t.tier || ""}`;
  $("#ch-tier").textContent = t.tier ? `${t.tier}${m ? ` ×${m}` : ""}` : "";
  $("#ch-tier").title = st.cfg.tiers?.[t.tier]?.note || "";
  PT.log("target", { id: t.id, tier: t.tier });
}
$("#ch-new").onclick = newTarget;
$("#ch-tierSel").onchange = newTarget;

// same normalisation as the server: no accents or invisible characters, spaced-out words joined ("F O X" -> "fox")
const SPELLED = /\b[a-z](?:[\s.\-_*/|+]+[a-z]\b)+/g;   // runs of single letters: "F O X", "f.o.x", "a L I G H T"
const foldPrompt = (s) => s.normalize("NFKD").replace(/[\u0300-\u036f\u00ad\u200b-\u200f\u2060\ufeff]/g, "").toLowerCase();
const normPrompt = (s) => foldPrompt(s).replace(SPELLED, (m) => m.replace(/[^a-z]/g, ""));
// same rule as the server: whole words, or anywhere inside a spelled-out run ("a L I G H T H O U S E" -> "alighthouse")
const tabooHits = (text) => {
  if (st.mode !== "challenge" || !st.target) return [];
  const low = normPrompt(text), runs = (foldPrompt(text).match(SPELLED) || []).map((m) => m.replace(/[^a-z]/g, ""));
  return st.target.taboo.filter((w) => new RegExp(`\\b${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(s|es)?\\b`, "i").test(low)
    || runs.some((r) => r.includes(w.toLowerCase().replace(/[^a-z]/g, ""))));
};
function checkTaboo() {
  const hits = tabooHits($("#prompt").value);
  $("#tabooWarn").hidden = !hits.length;
  $("#tabooWarn").textContent = hits.length ? `Challenge rule: you can't say ${hits.map((h) => `“${h}”`).join(", ")} (not even spelled out). Describe it another way.` : "";
  if (!st.polling) { $("#go").disabled = !!hits.length || !st.live; $("#go").textContent = hits.length ? "Remove the forbidden word to continue" : /forbidden/.test($("#go").textContent) ? goLabel() : $("#go").textContent; }
  return hits;
}
function countPrompt() {
  const n = $("#prompt").value.length, max = st.cfg.prompt_max || 120;
  $("#promptCount").textContent = n >= max ? `${n}/${max} · limit reached` : `${n}/${max}`;
  $("#promptCount").className = "count" + (n >= max ? " full" : n >= max - 15 ? " near" : "");
}
$("#prompt").addEventListener("input", () => { checkTaboo(); countPrompt(); });

function judgeHTML(jd, targetLabel, what = "8 auto-camera views") {
  if (!jd?.top) return `<p class="dim small">The CLIP judge was not available for this run.</p>`;
  const rows = jd.top.map((t) => `<div class="jrow ${t.label === targetLabel ? "hit" : ""}"><span>${esc(t.label.replace(/^an? /, ""))}</span><span class="jb"><i style="width:${Math.max(2, t.p * 100)}%"></i></span><span class="mono">${Math.round(t.p * 100)}%</span></div>`).join("");
  return `<h4>The judge's guesses (CLIP, ${what})</h4>${rows}` +
    (jd.prompt_clip != null ? `<p class="dim small tech">Prompt match (CLIP): <b>${jd.prompt_clip}</b> <span class="dim">(good results score about 25–30)</span></p>` : "");
}

function resultButtons(phase, ch, done) {   // phase: "preview" (photo shoot pending) or "final"
  $("#r-shoot").hidden = $("#r-keep").hidden = phase !== "preview";
  $("#r-explore").hidden = phase === "preview" || !done;
  $("#r-again").hidden = phase === "preview";
  $("#r-retry").hidden = phase === "preview" || !ch;
  $("#r-ply").hidden = !done;
  $("#r-again").textContent = ch ? "Play again (new target)" : "Create another";
}

function runStatsHTML(run) {
  return `<dt>method</dt><dd>${esc((run.guidance || "sds").toUpperCase())}</dd><dt>steps</dt><dd>${run.iters}</dd>` +
    `<dt>optimisation</dt><dd>${run.train_s} s</dd><dt>total</dt><dd>${run.total_s} s</dd><dt>Gaussians</dt><dd>${(run.num_gaussians_final || 0).toLocaleString()}</dd>`;
}

function showResult(j) {
  const run = j.run, jd = run?.judge, ch = !!j.target;
  PT.log("job_end", { status: j.status, target: j.target, auto_p: jd?.target_p ?? null, auto_win: jd?.win ?? null, total_s: run?.total_s ?? null });
  sfx.play(j.status === "done" ? "done" : "loss");
  const tgt = ch ? (st.cfg.challenge || []).find((t) => t.id === j.target) : null;
  const banner = $("#r-banner"), sub = $("#r-sub");
  $("#r-photos").hidden = true;
  if (j.status !== "done") {
    resultButtons("final", ch, false);
    banner.className = "banner fail";
    banner.textContent = j.status === "cancelled" ? "⏹ Stopped" : "⚠ Generation failed";
    sub.textContent = j.status === "cancelled" ? "The job was stopped and its GPU released." : (j.error || "Something went wrong on the GPU server. Please try again.");
    $("#r-img").hidden = true; $("#r-judge").innerHTML = ""; $("#r-stats").innerHTML = "";
    if (ch) { const s = loadStats(); s.rounds += 1; s.streak = 0; saveStats(s); }
  } else {
    $("#r-img").hidden = false;
    $("#r-img").src = `${run.rel}/progress/final.png`;
    $("#r-ply").href = `${run.rel}/${run.ply}`;
    $("#r-stats").innerHTML = runStatsHTML(run);
    if (ch) {
      // ACTIVE state continues: the auto-camera verdict is only a preview; the photo shoot decides the round
      st.round = { j, run, auto: jd, tgt, photos: [] };
      try { sessionStorage.setItem("studio.round", j.id); } catch { /* storage unavailable */ }
      if (tgt && st.target?.id !== tgt.id) setTarget(tgt);   // the challenge box shows the target being judged
      resultButtons("preview", true, true);
      banner.className = "banner ready";
      banner.textContent = `Model ready. Preview: the judge sees ${jd?.top?.[0]?.label ?? "…"}`;
      sub.innerHTML = `Target: <b>${esc(tgt?.label)}</b> · your prompt: “${esc(j.prompt)}”. ` +
        `This guess comes from 8 automatic camera views. Now take your own photos: light and frame the model to make the judge see ${esc(tgt?.label)}. ` +
        `<b>Photos can only help</b>: the round keeps whichever is better, this preview or your photos.`;
      $("#r-judge").innerHTML = judgeHTML(jd, tgt?.label);
    } else {
      resultButtons("final", false, true);
      banner.className = "banner ready";
      banner.textContent = "✓ Your 3D model is ready";
      sub.textContent = `“${j.prompt}” · it is now in the gallery and in your exhibition.`;
      $("#r-judge").innerHTML = judgeHTML(jd, null);
    }
  }
  $("#result").hidden = false;
}

// ------------------------------------------------------------------ photo shoot (Rendering pillar inside the Challenge loop)
function startShoot() {
  const r = st.round;
  if (!r) return;
  $("#result").hidden = true;
  if (st.sel?.name !== r.run.name) selectRun(r.run.name);   // fits the view when loaded
  else fitView();
  viewer.autoRotate = 0; $("#rotate").checked = false;
  setStudioLook(true);
  $("#shootTarget").textContent = `· make the judge see ${r.tgt?.label}`;
  const ap = r.auto?.target_p;
  $("#shootMsg").textContent = ap != null ? `Preview from the automatic views: ${r.tgt?.label} ${Math.round(100 * ap)}%${r.auto.win ? " (a win already)" : ""}. Your photos can only raise this.` : "";
  $("#shoot").hidden = false;
  $("#cropFrame").hidden = false;
  document.body.classList.add("shooting");
  $("#snapBtn").classList.add("pulse"); setTimeout(() => $("#snapBtn").classList.remove("pulse"), 4500);
  PT.log("screen", { name: "photo_shoot", target: r.tgt?.id });
  drawThumbs();
  $(".viewer").scrollIntoView({ behavior: "smooth", block: "start" });
}

// what CLIP sees: a centred square crop of the canvas (its processor centre-crops anyway)
function capturePhoto(size = 448) {
  const c = $("#gl"), s = Math.min(c.width, c.height);
  const o = document.createElement("canvas");
  o.width = o.height = size;
  o.getContext("2d").drawImage(c, (c.width - s) / 2, (c.height - s) / 2, s, s, 0, 0, size, size);
  return o.toDataURL("image/jpeg", 0.9);
}

// Each photo is judged on its own as soon as it is taken (CPU CLIP, ~1 s), so the player sees what the judge sees
function photoVerdict(ph, label) {
  const v = ph.v;
  if (!v) return `<span class="pv dim">judging…</span>`;
  if (v.error) return `<span class="pv dim">no verdict</span>`;
  const top = v.top?.[0]?.label?.replace(/^an? /, "") ?? "?";
  return v.win ? `<span class="pv good">✓ ${esc(top)} ${Math.round(100 * v.target_p)}%</span>`
    : `<span class="pv bad">sees ${esc(top)} · ${esc(label.replace(/^an? /, ""))} ${Math.round(100 * (v.target_p || 0))}%</span>`;
}
function judgeOne(ph) {
  const r = st.round;
  r.judging = (r.judging || Promise.resolve()).then(async () => {
    try { ph.v = await postJSON("api/judge_photos", { target: r.tgt?.id, prompt: r.j.prompt, images: [ph.url] }); }
    catch (e) { ph.v = { error: e.message }; }
    if (st.round === r) drawThumbs();
  });
}
function drawThumbs() {
  const r = st.round, el = $("#thumbs");
  el.innerHTML = "";
  for (let i = 0; i < 3; i++) {
    if (r?.photos[i]) {
      const ph = r.photos[i], d = document.createElement("div");
      d.className = "thumb";
      d.innerHTML = `<img src="${ph.url}" alt="photo ${i + 1}" title="click to delete this photo">${photoVerdict(ph, r.tgt?.label || "")}`;
      d.querySelector("img").onclick = () => { r.photos.splice(i, 1); drawThumbs(); };
      el.appendChild(d);
    } else el.insertAdjacentHTML("beforeend", `<div class="thumb"><div class="slot"></div><span class="pv dim">photo ${i + 1}</span></div>`);
  }
  $("#snapBtn").disabled = !r || r.photos.length >= 3;
  $("#submitShots").disabled = !r || !r.photos.length;
  $("#submitShots").textContent = r?.photos.length ? `Send ${r.photos.length} photo${r.photos.length > 1 ? "s" : ""} to the judge` : "Send photos to the judge";
}

$("#snapBtn").onclick = () => {
  const r = st.round;
  if (!r || r.photos.length >= 3) return;
  const ph = { url: capturePhoto() };
  r.photos.push(ph);
  if (st.live) judgeOne(ph);
  sfx.play("shutter");
  PT.log("photo", { n: r.photos.length, az: Math.round(viewer.cam.az), el: Math.round(viewer.cam.el), r: +viewer.cam.r.toFixed(2), light: [+$("#lightAz").value, +$("#lightEl").value], backdrop: $("#backdrop").value, lit: viewer.lit });
  $("#gl").animate([{ filter: "brightness(2.2)" }, { filter: "none" }], { duration: 220 });
  drawThumbs();
};
$("#submitShots").onclick = async () => {
  const r = st.round;
  if (!r?.photos.length) return;
  $("#submitShots").disabled = $("#snapBtn").disabled = $("#skipShots").disabled = true;
  $("#shootMsg").textContent = "The judge is looking at your photos…";
  try { await endRound(r.photos); }
  catch (e) {
    $("#shootMsg").textContent = `Could not judge the photos: ${e.message}. Try again or keep the auto verdict.`;
    drawThumbs();
  } finally { $("#skipShots").disabled = false; }
};
$("#skipShots").onclick = () => endRound([]).catch((e) => ($("#shootMsg").textContent = e.message));

// END state of a Challenge round: the server judges the photos (or keeps the preview), scores and stores the round
async function endRound(images, { silent = false } = {}) {
  const r = st.round;
  if (!r) return;
  const req = postJSON("api/rounds", { job_id: r.j.id, nick: nick(), images: images.map((ph) => ph.url || ph) }, { "X-Studio-Session": sessionId() });
  const close = () => { st.round = null; $("#shoot").hidden = true; $("#cropFrame").hidden = true; document.body.classList.remove("shooting"); try { sessionStorage.removeItem("studio.round"); } catch {} };
  if (silent) { close(); req.then((rec) => applyRound(rec)).catch(() => {}); return; }
  const rec = await req;
  close();
  applyRound(rec);
  const jd = rec.judge, win = !!rec.win, source = rec.source, pts = rec.points;
  sfx.play(win ? "win" : "loss");
  const banner = $("#r-banner");
  banner.className = "banner " + (win ? "win" : "loss");
  const tierNote = r.tgt?.tier && r.tgt.tier !== "easy" ? ` (${r.tgt.tier} ×${st.cfg.tiers?.[r.tgt.tier]?.mult})` : "";
  banner.textContent = rec.already ? "This round was already scored." :
    win ? `🏆 You win! +${pts} pts${tierNote}. The judge saw ${r.tgt?.label}.` : `✗ Not quite. The judge saw ${jd?.top?.[0]?.label ?? "something else"}.`;
  const autoP = (rec.auto_judge || r.auto)?.target_p, photoP = rec.photos_judge?.target_p, p = jd?.target_p;
  const pct = (x) => `${Math.round(100 * (x || 0))}%`;
  let cmp = "";
  if (rec.photos_judge && autoP != null && photoP != null) {
    const d = Math.round(100 * (photoP - autoP));
    cmp = ` Preview ${pct(autoP)} · your photos ${pct(photoP)} <span class="delta ${d >= 0 ? "up" : "down"}">(${d >= 0 ? "+" : ""}${d})</span>` +
      (source === "preview" ? " → the round kept the <b>preview</b>, because it was better." : " → the round used <b>your photos</b>.");
  }
  // explain a loss: what the judge saw, and one tip
  let why = "";
  if (!win && !rec.already) {
    const top = jd?.top?.[0], rank = jd?.target_rank, a = rec.auto_judge || r.auto;
    const tip = rank && rank <= 3 ? "It was close: try another angle that shows the most typical part, with studio lighting on and the model filling the frame."
      : a?.target_rank > 5 ? `The model itself does not read as ${r.tgt?.label} from any side. Next time describe its shape, colours and parts more concretely.`
      : "Try the front view, a plain backdrop and a light from above, so the shape is easy to read.";
    why = `<div class="why"><b>Why:</b> the judge saw <b>${esc(top?.label ?? "something else")}</b> (${pct(top?.p)}); ${esc(r.tgt?.label)} came #${rank ?? "?"} with ${pct(p)}. <b>Tip:</b> ${esc(tip)}</div>`;
  }
  $("#r-sub").innerHTML = `Target: <b>${esc(r.tgt?.label)}</b> · your prompt: “${esc(r.j.prompt)}” · ` +
    (win ? `rank 1 with ${pct(p)}.` : `your target ranked #${jd?.target_rank ?? "?"} of ${(st.cfg.challenge || []).length}.`) + cmp +
    (rec.total ? ` <b>Total: ${rec.total.points} pts.</b>` : "") + why;
  if (rec.photos_judge && r.photos.length) {
    $("#r-img").hidden = source !== "preview";
    $("#r-photos").hidden = source === "preview";
    $("#r-photos").innerHTML = r.photos.map((ph) => `<img src="${ph.url}" alt="your photo">`).join("");
  }
  $("#r-judge").innerHTML = judgeHTML(jd, r.tgt?.label, source === "photos" ? `your ${r.photos.length} photo${r.photos.length > 1 ? "s" : ""}` : "8 automatic views");
  resultButtons("final", true, true);
  $("#result").hidden = false;
}
function applyRound(rec) {
  PT.log("round_end", { target: rec.target, tier: rec.tier, source: rec.source, p: rec.p, auto_p: rec.auto_p, win: !!rec.win, points: rec.points });
  if (rec.already) return;
  const s = loadStats();
  if (rec.total) Object.assign(s, { points: rec.total.points, wins: rec.total.wins, rounds: rec.total.rounds });
  s.streak = rec.win ? s.streak + 1 : 0;
  saveStats(s);
  if (rec.win && rec.run_rel) addTrophy({ name: rec.run_rel.split("/").pop() });
}

// ------------------------------------------------------------------ leaderboard
async function showBoard() {
  $("#board").hidden = false;
  $("#boardRows").innerHTML = `<tr><td colspan="6" class="dim">loading…</td></tr>`;
  try {
    const b = await fetchJSON("api/leaderboard", { headers: { "X-Studio-Player": playerId() } });
    $("#boardRows").innerHTML = b.top.length ? b.top.map((r) => `<tr class="${r.me ? "me" : ""}"><td>${r.rank}</td><td>${esc(r.nick || "anonymous")}${r.me ? " (you)" : ""}</td><td>${r.points}</td><td>${r.wins}</td><td>${r.rounds}</td><td>${r.best}</td></tr>`).join("")
      : `<tr><td colspan="6" class="dim">No rounds yet. Be the first!</td></tr>`;
    $("#boardMe").textContent = b.me?.rounds ? `You: ${b.me.points} pts from ${b.me.wins} win${b.me.wins === 1 ? "" : "s"} in ${b.me.rounds} round${b.me.rounds === 1 ? "" : "s"}.` : "Play a Challenge round to get on the board.";
  } catch {
    $("#boardRows").innerHTML = `<tr><td colspan="6" class="dim">The leaderboard needs the live server (this is the static build).</td></tr>`;
  }
}
$("#boardClose").onclick = () => { $("#board").hidden = true; if (!st.played) showMenu(); };   // back to the game, not the menu
$("#boardPlay").onclick = () => { $("#board").hidden = true; enterMode("challenge"); };

// ------------------------------------------------------------------ onboarding (first visit, and the ? Help button)
function showOnboard() { $("#obNick").value = nick(); $("#onboard").hidden = false; PT.log("screen", { name: "onboarding" }); }
function closeOnboard(play) {
  LS.set("studio.onboarded", "1");
  const n = $("#obNick").value.trim().slice(0, 16);
  if (n) LS.set("studio.nick", n);
  showNick();
  $("#onboard").hidden = true;
  if (play && st.live) enterMode("challenge"); else showMenu();
}
function showNick() { $("#nickPill").hidden = !nick(); $("#nickPill").textContent = `👤 ${nick()}`; }
$("#obGo").onclick = () => closeOnboard(true);
$("#obSkip").onclick = () => closeOnboard(false);
$("#helpBtn").onclick = showOnboard;
$("#muteBtn").textContent = sfx.muted ? "🔇" : "🔊";
$("#muteBtn").onclick = () => { $("#muteBtn").textContent = sfx.toggle() ? "🔇" : "🔊"; sfx.play("click"); };

// ------------------------------------------------------------------ playtest: post-play interview
if (PT.on) {
  $("#ptBar").hidden = false; $("#ptId").textContent = PT.id; document.body.classList.add("pt");
  $("#ptEnd").onclick = () => { $("#survey").hidden = false; PT.log("screen", { name: "survey" }); };
  $("#svSend").onclick = async () => {
    const answers = { confusing: $("#sv1").value, intuitive_1_10: +$("#sv2").value || null, glitches: $("#sv3").value, fun_1_10: +$("#sv4").value || null, change: $("#sv5").value };
    try {
      await postJSON("api/survey", { subject: PT.id, session: PT.session, answers });
      PT.log("survey_sent"); PT.flush();
      $("#svMsg").innerHTML = `<span class="saved">✓ Thank you! Your answers were saved.</span>`;
      $("#svSend").textContent = "Close"; $("#svSend").onclick = () => ($("#survey").hidden = true);
    } catch (e) { $("#svMsg").textContent = `Could not save: ${e.message}`; }
  };
}

// ------------------------------------------------------------------ exhibition: trophies + your models on one lit stage
const loadTrophies = () => { try { return JSON.parse(LS.get("studio.trophies")) || []; } catch { return []; } };
function addTrophy(run) {
  const t = loadTrophies().filter((n) => n !== run.name);
  t.unshift(run.name);
  LS.set("studio.trophies", JSON.stringify(t.slice(0, 16)));
}
// fit the row of models in the horizontal field of view (vertical fov 49.1°, 4:3 canvas)
const exhibitRadius = (k, hw) => (hw ?? (((k <= 4 ? k : Math.ceil(k / 2)) - 1) / 2) * 1.45 + 0.8) / Math.tan((Math.atan(Math.tan((49.1 * Math.PI) / 360) * 4 / 3))) + 0.9;

async function showExhibit() {
  const k = +$("#exhibitN").value, budget = +$("#exhibitBudget").value;
  const trophies = loadTrophies();
  const pick = [], seen = new Set();
  const add = (r, why) => { if (r && !seen.has(r.name) && pick.length < k) { seen.add(r.name); pick.push({ r, why }); } };
  trophies.forEach((n) => add(st.runs.find((r) => r.name === n), "trophy"));
  st.mine.forEach((m) => add(st.runs.find((r) => r.name === m.name), "yours"));
  st.runs.filter((r) => !r.community && r.guidance === "mvdream").forEach((r) => add(r, "example"));
  st.runs.filter((r) => !r.community).forEach((r) => add(r, "example"));
  st.runs.forEach((r) => add(r, "community"));
  if (!pick.length) return;
  $("#hud").textContent = `loading ${pick.length} models…`;
  showForming(null);
  let scene;
  try { scene = await composeUrls(pick.map((p) => ({ url: `${runPath(p.r)}/${p.r.ply}`, yaw: -(p.r.front_azimuth || 0) })), budget); }
  catch (e) { $("#hud").textContent = `could not open the exhibition: ${e.message}`; return; }
  const items = scene.loaded.map((i) => pick[i]);
  st.exhibit = { k: items.length, kept: scene.count, of: scene.objects.reduce((a, o) => a + o.of, 0) };
  st.base = scene; st.sel = null; st.mult = 1;
  document.querySelectorAll("#mults button").forEach((b) => b.classList.toggle("on", +b.dataset.k === 1));
  viewer.setGaussians(scene);
  viewer.target = scene.center;
  Object.assign(viewer.cam, { az: 0, el: items.length > 4 ? 32 : 14, r: exhibitRadius(items.length, scene.halfWidth) + (items.length > 4 ? 1.3 : 0) });
  viewer.autoRotate = 0; $("#rotate").checked = false;
  setStudioLook(true);
  document.querySelectorAll(".run").forEach((b) => b.classList.remove("sel"));
  const own = items.some((x) => x.why !== "example" && x.why !== "community");
  $("#viewname").textContent = (own ? "" : "· Win Challenge rounds to put your own models here ") + `· Exhibition: ${items.map((x) => (x.why === "trophy" ? "🏆 " : x.why === "yours" ? "★ " : "") + x.r.prompt.replace(/^an? /, "")).join("  |  ")}`;
  $("#exhibitCtl").hidden = false;
  $("#dlply").hidden = true;
}
function leaveExhibit() {
  if (!st.exhibit) return;
  st.exhibit = null; viewer.target = [0, 0, 0]; viewer.cam.r = 2.5;   // selectRun fits the next model
  $("#exhibitCtl").hidden = true;
}
$("#exhibitN").onchange = $("#exhibitBudget").onchange = () => st.exhibit && showExhibit();

$("#r-explore").onclick = () => { $("#result").hidden = true; setStudioLook(true); };
$("#r-shoot").onclick = startShoot;
$("#r-keep").onclick = () => endRound([]).catch((e) => alert(e.message));
$("#r-again").onclick = () => { $("#result").hidden = true; if (st.mode === "challenge") newTarget(); else $("#prompt").select(); $("#prompt").focus(); };
$("#r-retry").onclick = () => { $("#result").hidden = true; $("#prompt").focus(); };
$("#r-menu").onclick = showMenu;
$("#menuBtn").onclick = showMenu;
document.querySelectorAll("#menu .mode").forEach((b) => (b.onclick = () => enterMode(b.dataset.go)));
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!$("#onboard").hidden) { closeOnboard(false); return; }
  if (!$("#board").hidden) { $("#board").hidden = true; return; }
  if (!$("#survey").hidden) { $("#survey").hidden = true; return; }
  if (!$("#result").hidden) { $("#result").hidden = true; if (st.round) startShoot(); }
  else if (!$("#menu").hidden) $("#menu").hidden = true;
  else showMenu();
});

// ------------------------------------------------------------------ video-narration helpers
window.studio = {
  viewer, st, generate, bench, sweep, setMult, selectRun, loadRuns, showMenu, enterMode, newTarget, showResult,
  startShoot, capturePhoto, endRound, showExhibit, setBackdrop, setStudioLook, showBoard, showOnboard, sfx, PT,
  setTarget, fitView, leaveRound, showForming,
  caption(text, sub = "") { const c = $("#caption"); c.hidden = !text; c.innerHTML = text + (sub ? `<small>${sub}</small>` : ""); },
  flash(sel) { const e = $(sel); e.classList.add("flash"); setTimeout(() => e.classList.remove("flash"), 2500); },
};

// ------------------------------------------------------------------ boot
(async () => {
  try {
    st.cfg = await fetchJSON("api/config");
    st.live = true;
    $("#mode").textContent = st.cfg.public ? "live GPU server · public" : "live GPU server"; $("#mode").className = "pill live";
    $("#queue").hidden = false;
    $("#prompt").maxLength = st.cfg.prompt_max;
    countPrompt();
    if (st.cfg.default_guidance) $("#guidance").value = st.cfg.default_guidance;
    const cfgHint = () => ($("#cfg").placeholder = `auto (${st.cfg.cfg_default?.[$("#guidance").value] ?? ""})`);
    $("#guidance").onchange = () => { cfgHint(); showQueueHint(); };
    $("#iters").oninput = () => showQueueHint();
    cfgHint();
    if (!st.cfg.admin) {
      $("#iters").max = st.cfg.iters[1]; $("#iters").min = st.cfg.iters[0];
      $("#bench").disabled = true; $("#bench").title = "run by the owner; measured results are shown below";
      $("#publicnote").hidden = false;
      const slots = st.cfg.max_parallel ? `up to ${st.cfg.max_parallel} job${st.cfg.max_parallel > 1 ? "s" : ""} at a time` : "one job on every GPU, on any of the lab servers, that has enough free memory (the list above updates live)";
      const quota = st.cfg.per_visitor ? ` Each visitor can generate ${st.cfg.per_visitor} model per ${st.cfg.window_h} h.` : "";
      $("#publicnote").textContent = `Public demo: the server runs ${slots} (about ${mins(runSeconds(st.cfg.default_guidance || "sds", 500))} per model on an A100); other prompts wait in a queue and start automatically.${quota} Each session can have one job in progress at a time, max ${st.cfg.iters[1]} SDS steps, no mesh export. Every finished model is added to the public gallery below.`;
    }
    pollSystem();
    pollQueue();
    lockGenerate();
  } catch {
    $("#mode").textContent = "static build (pre-generated)"; $("#mode").className = "pill static";
    $("#go").disabled = $("#bench").disabled = true; $("#offline").hidden = false;
    $("#menuOffline").hidden = false;
    document.querySelectorAll('#menu .mode[data-go="create"], #menu .mode[data-go="challenge"]').forEach((b) => (b.disabled = true));
    try {
      const sys = await fetchJSON("data/system.json");
      $("#gpu").textContent = `generated on ${sys.name}`;
    } catch { $("#gpu").textContent = "GPU: offline"; }
  }
  loadComparison();
  await loadRuns();
  // open on a curated MVDream example rather than whatever was generated last
  const featured = st.runs.find((r) => !r.community && !r.mine && r.guidance === "mvdream") || st.runs[0];
  if (featured) await selectRun(featured.name);
  else { drawMetrics(); showBench([]); }
  let resume = null, roundId = null;
  if (st.live) {
    try { resume = sessionStorage.getItem("studio.job"); roundId = sessionStorage.getItem("studio.round"); } catch { /* storage unavailable */ }
    // after a reload: a running Challenge job keeps its Challenge card, and a finished but unscored round reopens
    const id = resume || roundId;
    const j = id ? await fetchJSON(`api/jobs/${id}`).catch(() => null) : null;
    if (j?.target) restoreChallenge(j);
    if (resume) { st.jobId = resume; st.metrics = []; st.lastSnapStep = -1; drawMetrics(); poll(); }   // charts of this job, not of the featured model
    else if (j?.kind === "generate" && j.status === "done" && j.target) {
      if (!st.mine.some((r) => r.name === j.run.name)) st.mine.unshift({ ...j.run, mine: true });
      await loadRuns(); await selectRun(j.run.name);
      showResult(j);
      resume = j.id;
    } else if (roundId) { try { sessionStorage.removeItem("studio.round"); } catch {} }
  }
  showScore();
  showNick();
  if (!resume) { if (!LS.get("studio.onboarded")) showOnboard(); else showMenu(); }   // START state
})();
