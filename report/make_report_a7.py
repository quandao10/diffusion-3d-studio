"""Build report/Assignment_7_Final.pdf (<= 4 pages): overview, playtest resolution, technical post-mortem, AI tool evaluation, links.
Numbers come from evidence/ (a7_hitches_before.csv / a7_hitches_after.csv, playtest/S*_events.json, guidance_comparison*.csv,
v1_render_single_browser.csv) and the real A7 round in evidence/a7/.

usage: LIVE_URL=... VIDEO_URL=... python report/make_report_a7.py
"""
import csv, json, os, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from browser import launch
from playwright.sync_api import sync_playwright

REPO = "https://github.com/quandao10/diffusion-3d-studio"
PAGES = "https://quandao10.github.io/diffusion-3d-studio/"
ZIP = REPO + "/archive/refs/tags/v1.0.0.zip"
LIVE = os.environ.get("LIVE_URL", "")
VIDEO = os.environ.get("VIDEO_URL", "")
EV = os.path.join(ROOT, "evidence")
PT = os.path.join(EV, "playtest")

# --- frame-time hitches, same 5-session protocol before (A6 build) and after (A7 build), both through the public URL
hit = {lab: list(csv.DictReader(open(os.path.join(EV, f"a7_hitches_{lab}.csv")))) for lab in ("before", "after")}
ACT = [("open_model", "open a gallery model"), ("photo_shoot", "open the photo shoot on a model"), ("exhibition", "open a 4-model exhibition")]


def hstat(lab, a):
    rs = [r for r in hit[lab] if r["action"] == a]
    mx = [float(r["max_frame_ms"]) for r in rs]
    return dict(med_max=statistics.median(mx), worst=max(mx), over50=sum(int(r["frames_over_50ms"]) for r in rs),
                over100=sum(int(r["frames_over_100ms"]) for r in rs), med=statistics.median(float(r["median_ms"]) for r in rs), n=len(rs))


hrows = ""
for a, label in ACT:
    b, f = hstat("before", a), hstat("after", a)
    hrows += (f"<tr><td>{label}</td><td class='c'>{b['med_max']:.0f} → <b>{f['med_max']:.0f}</b></td><td class='c'>{b['worst']:.0f} → {f['worst']:.0f}</td>"
              f"<td class='c'>{b['over100']} → <b>{f['over100']}</b></td><td class='c'>{b['over50']} → {f['over50']}</td>"
              f"<td class='c'>{1000 / b['med']:.0f} → <b>{1000 / f['med']:.0f}</b></td></tr>")
shoot_after = [r for r in hit["after"] if r["action"] == "photo_shoot"]
outlier = max(shoot_after, key=lambda r: float(r["max_frame_ms"]))
run2 = list(csv.DictReader(open(os.path.join(EV, "a7_hitches_after_run2.csv"))))   # repeat run, to check the outlier
run2_worst = max(float(r["max_frame_ms"]) for r in run2)
run2_shoot = max(float(r["max_frame_ms"]) for r in run2 if r["action"] == "photo_shoot")

# --- A6 rounds re-scored with the A7 rule (better of preview and photos). Preview winners from the think-aloud logs:
# S2 sailboat "Preview: the judge sees a sailboat" 41% (S2.md 09:15), S4 fox round 2 "Preview: the judge sees a fox" 51% (S4.md 10:18)
MULT = {"easy": 1.0, "medium": 1.5, "hard": 2.0}
PREVIEW_WON = {("S2", "sailboat"), ("S4", "fox", 2)}
rounds = []
for s in ["S1", "S2", "S3", "S4", "S5"]:
    k = 0
    for e in json.load(open(os.path.join(PT, f"{s}_events.json"))):
        if e["type"] == "round_end":
            r = e["data"]
            k += r["target"] == "fox"
            pw = (s, r["target"]) in PREVIEW_WON or (s, r["target"], k) in PREVIEW_WON
            new = max(r["points"], round(100 * r["auto_p"] * MULT[r["tier"]]) if pw else 0)
            rounds.append(dict(s=s, **r, preview_win=pw, new_points=new, new_win=r["win"] or pw))
old_pts, new_pts = sum(r["points"] for r in rounds), sum(r["new_points"] for r in rounds)
old_w, new_w = sum(r["win"] for r in rounds), sum(r["new_win"] for r in rounds)
hurt = [r for r in rounds if r["source"] == "photos" and r["p"] < r["auto_p"]]

# --- generation numbers (measured, 5 prompts each)
gc = list(csv.DictReader(open(os.path.join(EV, "guidance_comparison.csv"))))
g = lambda m, k: statistics.mean(float(r[k]) for r in gc if r["method"] == m)
steps = {n: statistics.mean(float(r["total_s"]) for r in csv.DictReader(open(os.path.join(EV, f"guidance_comparison_it{n}.csv")))) for n in (300, 800, 1200)}
render = list(csv.DictReader(open(os.path.join(EV, "v1_render_single_browser.csv"))))
single = next(r for r in render if r["setting"].startswith("single model, studio"))
exh = next(r for r in render if r["setting"].startswith("exhibition 4"))
beta = list(csv.DictReader(open(os.path.join(EV, "beta_render.csv"))))
exh_hi = next(float(r["fps_raf"]) for r in beta if r["setting"].startswith("exhibition 4"))
# A7 A/B under the same load: A6 build (port 8562) and v1.0 build (port 8561), interleaved twice, while every GPU of the test
# machine was at 100 % from other users' jobs
ab = {k: [list(csv.DictReader(open(os.path.join(EV, f"a7_render_ab_{k}_run{i}.csv")))) for i in (1, 2)] for k in ("a6", "v1")}
abf = lambda k, pre: [float(r["fps_raf"]) for run in ab[k] for r in run if r["setting"].startswith(pre)]
abg = lambda k, pre: statistics.mean(float(r["gpu_ms"]) for run in ab[k] for r in run if r["setting"].startswith(pre))
rng = lambda xs: f"{min(xs):.0f}–{max(xs):.0f}" if round(min(xs)) != round(max(xs)) else f"{min(xs):.0f}"

ACTIONS = [
    ("Photo-shoot layout", "5/5",
     "Shoot controls moved out of the 3D view into a bar under the canvas (stacked on phones), HUD hidden while shooting. The shoot opens with "
     "<i>fit view</i>: centre and radius from the 2–98 % percentiles of opaque splats, so stray splats don't zoom it out; <i>reset view</i> uses the same fit. "
     "A dashed square shows exactly the crop the judge gets.",
     "Real round on the live build (Fig. 2): model fully visible, 2 photos judged in place."),
    ("Fair photo scoring", "3/5",
     "The server now keeps the better of the preview verdict and the photo verdict (win first, then confidence), so photos can only help. "
     "Each photo is judged as soon as it is taken (“✓ lighthouse 94 %” / “sees a castle · target 12 %”). A loss now says what the judge saw, "
     "the target's rank, and one tip.",
     f"A6 rounds re-scored with the new rule: <b>{old_w}/{len(rounds)} → {new_w}/{len(rounds)} wins, {old_pts} → {new_pts} pts</b> "
     f"(S2 sailboat and S4's 2nd fox had winning previews). Two A7 rounds on the live build: preview castle → photos lighthouse 71 % (win); "
     f"preview lighthouse 21 % (cupcake 20 %) → photos 42 %, +63 pts (Fig. 3)."),
    ("Round state", "4/5",
     "Leaving a shoot (menu, Esc, new model) now asks first, then scores with the photos already taken. A reload during a job restores the Challenge "
     "card and the progress; an unscored finished round reopens its result. While training, the main viewer shows the model forming from 4 sides "
     "with “step X of 500 · about N left” (Fig. 1). The broken placeholder image and the “starting / #1 in queue” mix-up are gone.",
     "Real round: reload at step ~75 brought back target, prompt and forming view (all 3 checks true)."),
    ("Frame-time hitches", "3/5",
     "PLY download + parse + texture packing moved into a module Web Worker (LRU cache of 12 models, buffers transferred, not copied); the "
     "exhibition's LOD compose also runs there. Removed the CSS <code>backdrop-filter</code> blur behind the shoot panel, which was halving the frame rate.",
     "Table below. Typical worst frame cut 4–8×; the &lt; 50 ms target is <b>not fully met</b>: 0–2 frames per action are still 50–133 ms "
     "(first GPU upload + first sort are still on the main thread)."),
    ("UI fixes", "5/5",
     "Badge overlap, playtest bar moved bottom-left, prompt counter “n/120”, forbidden-word warning right under the prompt and the button disabled, "
     "spelled-out words caught on client and server (“F O X”, “a F O X”, “f.o.x”, accents, zero-width characters; “a box of oxen” still allowed), leaderboard "
     "<i>Close</i> returns to the game, survey thank-you stays, phone page no longer scrolls sideways, technical fields hidden in Challenge mode.",
     "Scripted check on the live URL (<code>scripts/a7_check.py</code>): all pass, no console errors; phone width 390 = viewport."),
]
act_rows = "".join(f"<tr><td><b>{n}.</b> {t}<br><span class='dim'>reported {k}</span></td><td>{d}</td><td>{e}</td></tr>"
                   for n, (t, k, d, e) in enumerate(ACTIONS, 1))

links = [("Play (live, lab GPU servers)", LIVE), ("Demo video", VIDEO), ("GitHub repo", REPO), ("Final build v1.0.0 (zip)", ZIP),
         ("Static build (GitHub Pages, no GPU: gallery, viewer, exhibition)", PAGES)]
link_rows = "".join(f"<tr><td>{a}</td><td>{f'<a href={chr(34)}{u}{chr(34)}>{u}</a>' if u else '<i>to be added</i>'}</td></tr>" for a, u in links)

html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
body {{ font: 8.9pt/1.32 "DejaVu Sans", Arial, sans-serif; color: #111; margin: 0; }}
h1 {{ font-size: 14pt; margin: 0 0 2px; color: #1b3a5c; }} .meta {{ color: #333; font-size: 8.3pt; margin-bottom: 3px; }}
h2 {{ font-size: 10.6pt; color: #1b3a5c; margin: 8px 0 3px; border-bottom: 1px solid #c9d6e3; padding-bottom: 1px; }}
h3 {{ font-size: 9.2pt; margin: 6px 0 1px; }}
p {{ margin: 2px 0 4px; }} ul, ol {{ margin: 1px 0 4px 16px; padding: 0; }} li {{ margin: 1px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 7.9pt; margin: 3px 0 5px; }}
th, td {{ border: 1px solid #cfd8e2; padding: 2px 4px; text-align: left; vertical-align: top; }} th {{ background: #eef3f8; }}
td.c {{ text-align: center; white-space: nowrap; }} .dim {{ color: #666; font-size: 7.3pt; }}
.figs {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; margin: 4px 0; }}
.figs img {{ width: 100%; border: 1px solid #cfd8e2; border-radius: 3px; }} .cap {{ font-size: 7.3pt; color: #444; }}
code {{ font-size: 7.8pt; }} a {{ color: #1a56a8; }} .note {{ background: #fff8e6; border: 1px solid #f0d9a0; padding: 3px 6px; border-radius: 4px; }}
.pb {{ break-before: page; }}
</style></head><body>
<h1>Assignment 7: Final Submission (v1.0) and Post-Mortem</h1>
<div class="meta"><b>Minh Quan Dao (qd66)</b> · CS 549 · Interactive Diffusion-Based 3D Generation Studio · Pillars: Procedural Generation + Rendering</div>

<h2>1. Overview</h2>
<p><b>Diffusion 3D Studio</b> is a browser game built on a text-to-3D pipeline. In a <b>Challenge</b> round the game gives you a secret object
(40 targets, 3 difficulty tiers) and forbidden words. You describe the object, and a diffusion model builds it as 3D Gaussians on a lab GPU in about two minutes.
Then you light and photograph your model, and a CLIP judge guesses which of the 40 objects it shows. Points = 100 × confidence × difficulty, scored on the server and kept on a leaderboard.</p>
<ul>
<li><b>Pillar 1, procedural generation:</b> DreamGaussian-style score distillation (SDS) into 3D Gaussians. I measured 5 guidance methods and picked
<b>MVDream</b> (multi-view diffusion), which fixes the two-faced “Janus” models plain Stable Diffusion gives (CLIP {g('mvdream', 'clip_score'):.1f} vs {g('sds', 'clip_score'):.1f}, about {g('mvdream', 'total_s'):.0f} s per model, 500 steps).</li>
<li><b>Pillar 2, rendering:</b> my own WebGL2 Gaussian-splat renderer: EWA projection, depth sort in a Web Worker, lighting from each splat's shortest axis,
soft ground shadow, photo shoot, and a multi-model exhibition with level of detail. {float(single['fps_raf']):.0f} FPS for one model ({int(single['gaussians']):,} splats) and
{float(exh['fps_raf']):.0f}–{exh_hi:.0f} FPS for 4 models ({int(exh['gaussians']):,} splats) in headless Chrome (A5/A6 measurements), above the ≥ 30 FPS target.</li>
<li><b>Hosting:</b> a FastAPI server schedules jobs over 5 lab servers (36 GPUs) and is public through a Cloudflare tunnel. A static build on GitHub Pages works without a GPU.</li>
</ul>
<p><b>A7 work (buffer and polish, no new features):</b> the 5 action items from the A6 playtest, a fix for the
spelled-out forbidden words, and a re-measurement with the same protocols.
<span class="dim">The A6 playtest used 5 simulated subjects (AI agents with player personas), as approved by the instructor. It is not a study with real players.</span></p>

<h2>2. Playtest resolution</h2>
<table><tr><th style="width:17%">A6 action item</th><th>What I changed</th><th style="width:30%">How I checked it</th></tr>{act_rows}</table>

<h3>Frame-time hitches, before vs after (same 5 fresh sessions per action, headless Chrome, through the public URL)</h3>
<table><tr><th>action</th><th>longest frame, median of 5 (ms)</th><th>worst of 5 (ms)</th><th>frames &gt; 100 ms (all 5)</th><th>frames &gt; 50 ms (all 5)</th><th>typical FPS</th></tr>{hrows}</table>
<p class="dim">Each session records every frame for 4 s after the action (<code>scripts/hitch_bench.py</code>, <code>evidence/a7_hitches_*.csv</code>).
One “after” photo-shoot session had a single {float(outlier['max_frame_ms']) / 1000:.1f} s stall (session {outlier['session']}). It is included in the table.
A full repeat run (<code>a7_hitches_after_run2.csv</code>) had a worst photo-shoot frame of {run2_shoot:.0f} ms and a worst frame overall of {run2_worst:.0f} ms{'' if run2_shoot < 500 else ', so the stall is real and still open'}. The photo-shoot FPS gain comes from removing the blur overlay.
<b>No rendering regression:</b> I re-ran the A5/A6 render benchmark while every GPU of the test machine was at 100 % from other users' jobs.
Both builds slowed down, so I ran them interleaved under the same load (<code>evidence/a7_render_ab_*.csv</code>). One model: A6 {rng(abf('a6', 'single model, studio'))} vs v1.0 {rng(abf('v1', 'single model, studio'))} FPS.
4-model exhibition: {rng(abf('a6', 'exhibition 4'))} vs {rng(abf('v1', 'exhibition 4'))} FPS. GPU time per frame: {abg('a6', 'single model, studio'):.1f} vs {abg('v1', 'single model, studio'):.1f} ms.
The GPU cost is the same. v1.0 was a few FPS lower in both runs, which is within the noise on a shared machine, but I note it. The exhibition sits right at the 30 FPS target when the GPU is shared.</p>

<div class="figs">
<div><img src="../docs_assets/a7_forming.png"><div class="cap">Fig. 1. While the GPU trains, the viewer shows the model forming from 4 sides, with step and time left.</div></div>
<div><img src="../docs_assets/a7_shoot.png"><div class="cap">Fig. 2. Photo shoot: camera fitted to the model, crop square = what the judge sees, controls under the canvas.</div></div>
<div><img src="../docs_assets/a7_verdict.png"><div class="cap">Fig. 3. Verdict: preview vs photos, which one the round used, points.</div></div>
</div>

<h2>3. Technical post-mortem</h2>
<h3>3.1 Two-faced models (Janus problem) and choosing the generator</h3>
<p>Plain SDS asks a 2D model “does this look like a corgi?” from every camera angle, and the 2D model always prefers a front face. So the optimisation painted a face on the back as well.
I added four guidance options to the trainer (CSD, NFSD, ISM, MVDream) and ran all five on the same 5 prompts with a fixed seed. MVDream scores 4 views
of the object together, so it knows they belong to one object, and it was the only one without double faces. It costs more: {g('mvdream', 'peak_vram_mb') / 1024:.1f} GB VRAM vs {g('sds', 'peak_vram_mb') / 1024:.1f} GB,
and {g('mvdream', 'total_s'):.0f} s vs {g('sds', 'total_s'):.0f} s. I then swept the step count. 300 steps were blurry, while 800 and 1200 over-saturated and took {steps[800]:.0f} s and {steps[1200]:.0f} s.
500 steps was the best trade-off for a game round.</p>
<h3>3.2 Making generation fast enough for a game</h3>
<p>My first plan followed DreamFusion, which optimises a NeRF. NeRF rendering queries a network at many points along every pixel's ray, and SDS needs thousands of renders.
The DreamFusion paper reports about 1.5 hours per model on a TPUv4 <i>(paper number; I did not run a NeRF)</i>. Gaussians are rasterised directly, so one of my models
trains in under a minute with SDS and about two minutes with MVDream on one A100. That is what makes a round playable.</p>
<h3>3.3 Sharing lab GPUs with other people</h3>
<p>The lab GPUs are shared, so the scheduler had to change three times. <b>(1)</b> First it used one exclusive GPU per job, so jobs waited whenever someone else's process held a card.
<b>(2)</b> Next it shared a GPU by free memory: a job starts on any GPU with ≥ 12 GB free, and the server polls <code>nvidia-smi</code>. <b>(3)</b> Finally it spreads jobs over 5 servers / 36 GPUs over ssh, with
remote processes the server can stop, and the queue shows an ETA. Most of the hard bugs were in process management: one stop command matched its own shell and killed it.
The free Cloudflare quick tunnel changes its URL on every restart, so I restart only the
server and keep the tunnel alive. For A7 I also added a <code>WEB_DIR</code> switch, because the live server reads the web folder live and every edit would have gone public at once.</p>
<h3>3.4 Rendering Gaussians in the browser</h3>
<p>WebGL has no sorting and no Gaussian primitive. I store all splat data in a float texture, sort by depth in a Web Worker, and draw one instanced quad per splat with
EWA projection. Splats have no normals, so I use each splat's shortest axis as the normal. That gives real lighting and a ground shadow. In my A5 test, lighting raised the judge's confidence on 3 of 6 models
(lighthouse 55 → 69 %) and changed the other 3 by at most 4 points, so it became a tool for the player rather than a fixed boost. The playtest showed the remaining problem was <i>hitches</i>, not average FPS. PLY parsing, packing and LOD composition
ran on the main thread, and a CSS blur overlay quietly cost half the frame rate in the photo shoot. Moving that work into a module worker removed the big freezes.
The last 50–130 ms frame comes from uploading the texture to the GPU and the first sort. Streaming that over several frames is the next fix, but it was out of scope for a no-new-features sprint.</p>
<h3>3.5 Making the game fair</h3>
<p>Two rule bugs only showed up in play. First, photos could lower a winning preview (both of S4's fox rounds). Second, “F O X” got past the forbidden-word check.
Both are now fixed on the server, not just in the UI. Scoring uses the better verdict, and prompts are normalised (Unicode NFKD, accents and zero-width characters removed,
spaced or dotted single letters joined) before the check. I tested the check against false positives such as “a box of oxen”.
Recording the final video found one more hole. In “a L I G H T H O U S E” the article “a” is also a single letter, so the join produced “alighthouse”, and the
whole-word check missed it. Inside a spelled-out run, a forbidden word now counts anywhere, on both the client and the server. My unit tests had not
covered this, so the case is now in <code>a7_check.py</code>.</p>

<h2>4. AI tool evaluation</h2>
<p><b>AI models inside the game.</b> The game is built on pretrained models: Stable Diffusion / MVDream for guidance, CLIP ViT-L/14 as the judge, and Kokoro text-to-speech
for the demo voiceover. They worked, but each brought its own limits. CLIP's guesses depend a lot on lighting and backdrop, which became part of the game. MVDream needs about 11 GB of VRAM,
which drove the GPU scheduler design.</p>
<p><b>AI coding assistant.</b> I used an AI coding assistant (Claude Code) throughout. It clearly sped me up on work that is large but well defined.
Examples are the FastAPI server and SQLite store, the WebGL2 renderer, the Playwright scripts that take screenshots, run benchmarks and record the demo videos, and the report generators.
Without it I would not have had time for the measured guidance comparison or the scripted before/after checks.</p>
<p>It also cost me time in three ways, and I had to check its work:</p>
<ul>
<li><b>Confident numbers that were never measured.</b> It wrote numbers into drafts that no file supported, such as NeRF training time. My rule became that every number
in a report must come from a file in <code>evidence/</code>. Paper numbers are labelled as paper numbers.</li>
<li><b>Risky shell commands.</b> A <code>pkill -f</code> pattern matched the assistant's own shell and killed it during a server restart. On shared lab machines, I now stop processes
only by exact PID.</li>
<li><b>Plausible but wrong code.</b> Some bugs only showed up in a real browser: a stale model loaded after a quick click, an invalid placeholder image, and a confirm dialog
fired by a background refresh. Running the real game headless after every change caught them, which reading the code did not.</li>
</ul>
<p>The A6 playtest itself used AI agents as simulated players (approved by the instructor). They found real, reproducible problems. All five reported the
photo-shoot layout, and S4's fox rounds showed the scoring bug. But they are not real people, so their fun ratings should not be over-read. <b>Overall:</b>
AI tools made the project possible in the time I had. The cost was steady checking: of numbers, of commands that touch shared machines, and of behaviour in the real browser.</p>

<h2>5. Links</h2>
<table>{link_rows}</table>
<p class="dim">Run it yourself: <code>bash scripts/setup_env.sh</code>, then <code>bash scripts/serve_public.sh</code> (Linux + NVIDIA GPU with ≥ 12 GB). Video recording:
<code>scripts/demo_script3.py</code>, <code>scripts/record_demo3.py</code>. Checks: <code>scripts/a7_check.py</code>, <code>scripts/a7_round.py</code>, <code>scripts/hitch_bench.py</code>.</p>
</body></html>"""

out_html = os.path.join(ROOT, "report", "report_a7.html")
open(out_html, "w").write(html)
with sync_playwright() as p:
    b = launch(p)
    pg = b.new_page()
    pg.goto("file://" + out_html)
    pg.wait_for_timeout(600)
    pg.pdf(path=os.path.join(ROOT, "report", "Assignment_7_Final.pdf"), format="Letter", print_background=True,
           margin=dict(top="0.45in", bottom="0.45in", left="0.5in", right="0.5in"))
    b.close()
print(f"wrote report/Assignment_7_Final.pdf · wins {old_w}->{new_w} pts {old_pts}->{new_pts} · photo rounds that hurt: {len(hurt)}")
