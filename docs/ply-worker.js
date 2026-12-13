// Off-main-thread model loading (A7 action item 4): fetch + PLY parse + texture packing, and exhibition composition.
// Parsed models stay cached here (a few, LRU) so the exhibition can be rebuilt without fetching again; the main thread
// receives fresh copies of the arrays as transferables, so nothing big is copied or computed while it draws.
import { parsePly, packTexture, compose } from "./splat.js";

const cache = new Map();   // url -> Promise<g>
const MAX = 12;

function get(url) {
  if (cache.has(url)) { const p = cache.get(url); cache.delete(url); cache.set(url, p); return p; }
  const p = fetch(url).then((r) => {
    if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
    return r.arrayBuffer();
  }).then(parsePly);
  p.catch(() => cache.delete(url));
  cache.set(url, p);
  while (cache.size > MAX) cache.delete(cache.keys().next().value);
  return p;
}

// copy of a splat set whose buffers can be transferred (the cached original stays here)
function outgoing(g, extra = {}) {
  const o = { ...g, ...extra };
  for (const k of ["pos", "col", "cov", "scale", "nrm"]) if (g[k]) o[k] = g[k].slice();
  const packed = packTexture(o);
  o.packed = packed;
  const bufs = [packed.data.buffer];
  for (const k of ["pos", "col", "cov", "scale", "nrm"]) if (o[k]) bufs.push(o[k].buffer);
  return [o, bufs];
}

onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === "load") {
      const [g, bufs] = outgoing(await get(m.url));
      postMessage({ id: m.id, g }, bufs);
    } else if (m.type === "compose") {
      const gs = await Promise.all(m.items.map((it) => get(it.url).catch(() => null)));
      const ok = m.items.map((it, i) => ({ g: gs[i], yaw: it.yaw, i })).filter((x) => x.g);
      if (!ok.length) throw new Error("no model of the exhibition could be loaded");
      const r = compose(ok, m.budget);
      r.loaded = ok.map((x) => x.i);
      const packed = packTexture(r);
      r.packed = packed;
      const bufs = [packed.data.buffer, r.pos.buffer, r.col.buffer, r.cov.buffer, r.nrm.buffer];
      postMessage({ id: m.id, g: r }, bufs);
    }
  } catch (err) {
    postMessage({ id: m.id, error: String(err?.message || err) });
  }
};
