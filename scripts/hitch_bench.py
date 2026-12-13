"""Frame-time hitches while content loads (A7 action item 4), in headless Chrome (WebGL2 on the GPU).

For each of 5 fresh sessions (new page, empty cache) it records every requestAnimationFrame interval while
  open_model     - a gallery model is selected (fetch + PLY parse + upload + first sort)
  photo_shoot    - a photo shoot opens on another model (what a player sees when the result screen closes)
  exhibition     - the 4-model exhibition opens (4 PLYs + LOD compose)
and reports the longest frame and the number of frames over 50 ms in the 4 s after the action starts.

usage: python scripts/hitch_bench.py URL LABEL      -> evidence/a7_hitches_LABEL.csv
"""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from browser import launch
from playwright.sync_api import sync_playwright

BASE, LABEL = sys.argv[1].rstrip("/"), sys.argv[2]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["a_cute_owl_plush_toy_mvdream_s0", "a_delicious_hamburger_s0", "corgi", "pineapple", "mushroom_house", "treasure_chest"]

REC = """() => { window.__ft = []; let last = performance.now();
  const f = (t) => { window.__ft.push([t, t - last]); last = t; if (window.__rec) requestAnimationFrame(f); };
  window.__rec = true; requestAnimationFrame(f); }"""
ACTIONS = {
    "open_model": "async (n) => { await studio.selectRun(n); }",
    "photo_shoot": """async (n) => { const run = studio.st.runs.find(r => r.name === n);
        studio.st.round = { j: { id: 'bench', prompt: run.prompt }, run, auto: null, tgt: { id: 'x', label: run.prompt }, photos: [] };
        studio.startShoot(); }""",
    "exhibition": "async () => { document.querySelector('#exhibitN').value = '4'; await studio.showExhibit(); }",
}

rows = []
with sync_playwright() as p:
    b = launch(p)
    for sess in range(5):
        for action, js in ACTIONS.items():
            ctx = b.new_context(viewport={"width": 1440, "height": 900})
            pg = ctx.new_page()
            pg.add_init_script("localStorage.setItem('studio.onboarded', '1')")
            pg.goto(BASE + "/")
            pg.wait_for_function("() => window.studio && studio.st.runs.length && studio.viewer.sortedCount > 0", timeout=120000)
            time.sleep(2)
            pg.evaluate("() => { document.querySelector('#menu').hidden = true; studio.viewer.autoRotate = 30; }")
            avail = pg.evaluate("() => studio.st.runs.map(r => r.name)")
            cur = pg.evaluate("() => studio.st.sel && studio.st.sel.name")
            names = [m for m in MODELS if m in avail and m != cur]
            name = names[sess % len(names)]
            pg.evaluate(REC)
            time.sleep(0.5)
            t0 = pg.evaluate("() => performance.now()")
            pg.evaluate(f"({js})({name!r})")
            pg.wait_for_function("() => studio.viewer.sortedCount > 0", timeout=60000)
            time.sleep(4)
            ft = pg.evaluate("() => { window.__rec = false; return window.__ft; }")
            win = [d for t, d in ft if t >= t0 and t <= t0 + 4000]
            row = dict(label=LABEL, session=sess + 1, action=action, model=name if action != "exhibition" else "4 models",
                       frames=len(win), max_frame_ms=round(max(win), 1), frames_over_50ms=sum(d > 50 for d in win),
                       frames_over_100ms=sum(d > 100 for d in win), median_ms=round(sorted(win)[len(win) // 2], 1))
            print(row, flush=True)
            rows.append(row)
            ctx.close()
    b.close()

out = os.path.join(ROOT, "evidence", f"a7_hitches_{LABEL}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("wrote", out)
