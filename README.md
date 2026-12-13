# Interactive Diffusion-Based 3D Generation Studio — v1.0, final release (Assignment 7)

**CS 549 · Minh Quan Dao (qd66) · Graphics pillars: Procedural Generation + Rendering**

Text prompt → frozen Stable Diffusion 2.1 guidance (Score Distillation Sampling) → optimised **explicit 3D Gaussians**
(official [DreamGaussian](https://github.com/dreamgaussian/dreamgaussian), Tang et al., ICLR 2024) → real-time
novel-view rendering (CUDA rasterizer + my own WebGL2 Gaussian-splatting viewer) → measured stress test.

| | |
|---|---|
| Final demo video v1.0 (3:12) | `video_v3/demo.mp4`: one uninterrupted Challenge round on the live studio (menu → round → verdict → leaderboard), then both pillars; recorded by `scripts/record_demo3.py` (voiceover `scripts/demo_script3.py`). → **YouTube: https://youtu.be/X_kv5RF4__c** |
| Earlier demo video (2:57) | `video/demo.mp4` (screen capture of the live studio: MVDream generation, queue/ETA/stop, guidance comparison, stress test; recorded by `scripts/record_demo2.py`) → **YouTube: https://www.youtube.com/watch?v=UGFzpFrmWcE** |
| Static web demo (GitHub Pages, read-only) | https://quandao10.github.io/diffusion-3d-studio/ (built from `docs/`) |
| Live studio (generation) | local NVIDIA GPU: `GPU=0 python server.py` → http://127.0.0.1:8549 |
| Reports | `report/Assignment_7_Final.pdf` (final release + post-mortem) · `report/Assignment_6_Feature_Complete.pdf` (feature freeze + playtest) · `report/Assignment_5_Beta.pdf` (Beta) · `report/Assignment_4_Alpha.pdf` (Alpha) · `report/Assignment_3_Final.pdf` (MVP) |

> **Plan vs. reality.** Assignment 2 specified an SDS-guided **NeRF** (differentiable volume rendering). This MVP keeps
> the same diffusion-guided loop — frozen 2D diffusion prior, random cameras, differentiable rendering, SDS gradients
> into a 3D representation, novel-view rendering — but optimises **3D Gaussians** with the official DreamGaussian code
> instead of a from-scratch NeRF, for speed and feasibility. It is *not* a NeRF and does *not* implement VSD/TRELLIS.

![progress](docs_assets/progress.png)

## What is mine vs. upstream

| Upstream (unmodified, pinned commit `69a3c70`) | Mine (this repo) |
|---|---|
| Gaussian model, densify/prune, SDS guidance (`guidance/sd_utils.py`), training step, PLY + mesh export, CUDA rasterizer (`diff-gaussian-rasterization`) | `scripts/train_logged.py` – wraps upstream `GUI.train_step` unchanged; logs SDS loss, timestep, per-parameter gradient norms, #Gaussians, peak VRAM, snapshots, views, turntable |
| | `scripts/benchmark_renderer.py` – stress test of the CUDA rasterizer (resolution / Gaussian count until OOM) |
| | `web/splat.js` – WebGL2 3D Gaussian splatting viewer (covariance → EWA projection, instanced quads, worker depth sort, premultiplied blending, GPU timer) |
| | `server.py` + `web/` – studio UI: prompt → GPU job, live progress/charts/log, viewer, stress tests |
| | `scripts/record_demo.py`, `scripts/tts.py` – demo-video capture (DevTools screencast) + voiceover |

The only change inside upstream is a one-line build fix (`#include <cfloat>` in `simple-knn/simple_knn.cu`, needed with
gcc 13 / CUDA 12.5), applied by `scripts/setup_env.sh`. The SD model key is passed to upstream's `StableDiffusion(hf_key=...)`
because `stabilityai/stable-diffusion-2-1-base` now returns HTTP 401; `Manojb/stable-diffusion-2-1-base` is a mirror of the same weights.

## Requirements

* Linux + NVIDIA GPU with ≥ 8 GB VRAM (tested: **A100-PCIE-40GB**, driver 560.28, CUDA toolkit 12.5 / nvcc, gcc 13.3, Ubuntu 24.04)
* conda, git, ffmpeg; ~10 GB disk (SD 2.1 weights ≈ 5 GB are downloaded from Hugging Face on first run)
* For the web viewer: any browser with WebGL2

## Build

```bash
git clone https://github.com/quandao10/diffusion-3d-studio.git && cd diffusion-3d-studio
CUDA_HOME=/usr/local/cuda-12.5 TORCH_CUDA_ARCH_LIST=8.0 bash scripts/setup_env.sh   # set the arch for your GPU (8.6 = RTX 30xx, 8.9 = RTX 40xx)
conda activate dreamgaussian
bash scripts/collect_env.sh            # writes evidence/environment.txt
```

`setup_env.sh` clones upstream DreamGaussian at the pinned commit into `third_party/`, creates the `dreamgaussian` conda env
(Python 3.10, torch 2.4.1+cu124, diffusers 0.27.2), and builds `diff-gaussian-rasterization`, `simple-knn`, `nvdiffrast`, `kiuikit`.

## Run

```bash
# 1) one text-to-3D run from the command line (≈ 2 min on an A100: 47 s SDS + mesh export + views)
GPU=0 bash scripts/run_text_to_3d.sh "a small red mushroom house" mushroom_house 0
#    -> results/mushroom_house/{mushroom_house_model.ply, *_mesh.obj, views/, progress/, turntable.mp4, metrics.jsonl, summary.json, training.log}

# 2) renderer stress test on the saved Gaussians
GPU=0 bash scripts/render_turntable.sh results/mushroom_house/mushroom_house_model.ply   # -> evidence/performance.csv

# 3) interactive studio (prompt -> live training monitor -> WebGL viewer -> stress tests)
GPU=0 python server.py --port 8549      # open http://127.0.0.1:8549  (ssh -L 8549:127.0.0.1:8549 for a remote GPU box)

# 4) static read-only site for GitHub Pages
python scripts/export_static.py         # -> docs/  (Settings → Pages → branch main, folder /docs)
```

## Final release v1.0 (Assignment 7): polish, no new features

The five action items from the A6 playtest, each re-checked on the live build (details and numbers: `report/Assignment_7_Final.pdf`).

* **Photo shoot layout**: controls in a bar under the canvas (stacked on phones), HUD hidden while shooting, camera opens fitted to
  the model (robust centre/radius from opaque splats; *reset view* uses the same fit), dashed square = exactly what the judge sees.
* **Fair scoring**: the server keeps the better of the preview verdict and the photo verdict, so photos can only help; each photo is
  judged as soon as it is taken; a loss explains what the judge saw and gives a tip.
* **Round state**: leaving a shoot asks first; a reload restores the Challenge card, progress and an unscored result; while training,
  the viewer shows the model forming from 4 sides with steps and time left.
* **Frame-time hitches**: PLY download/parse/packing and the exhibition's LOD compose run in a module worker (`web/ply-worker.js`,
  LRU cache, transferred buffers); the blur overlay behind the shoot panel is gone. Before/after: `evidence/a7_hitches_*.csv`
  (`scripts/hitch_bench.py`).
* **UI fixes**: prompt counter, forbidden-word warning under the prompt (spelled-out words such as “F O X” or “a L I G H T H O U S E”
  are caught on client and server), badge/playtest-bar overlaps, leaderboard *Close*, survey confirmation, phone overflow,
  technical fields hidden in Challenge mode. Checks: `scripts/a7_check.py <url>`, full round: `scripts/a7_round.py`.
* `WEB_DIR=web_dev` lets a second server test client changes without touching the live `web/` folder.

## Feature-complete build v1.0-rc (Assignment 6)

Feature freeze: everything below is in the build; after this only polish, optimisation and bug fixes.

* **Server-side scoring and persistence** (`store.py`, SQLite `run/studio.db`): a round is scored by the server from the
  job id (target, judge and points never come from the browser), each job can be scored once, and Challenge jobs survive a
  server restart. `POST /api/rounds` (photos or the auto verdict), `GET /api/leaderboard`.
* **Leaderboard** (menu) with a nickname chosen on the first visit; points, wins and trophies persist across visits.
* **40 Challenge targets in 3 difficulty tiers** (`configs/challenge.json`): easy ×1, medium ×1.5, hard ×2 points;
  difficulty picker in the Challenge box. Judge top-1 accuracy with 40 labels: 48/50 (`evidence/judge_eval.csv`; 49/50 with 20 labels).
* **Onboarding**: a "How to play" screen on the first visit (also behind **? Help**), a pulsing shutter button in the photo shoot,
  empty states (exhibition without trophies, static build without leaderboard).
* **Audio**: synthesised WebAudio effects (start, model ready, shutter, win, loss, clicks) with a mute toggle; no audio files.
* **Gallery moderation**: the owner (localhost) can hide community models (`POST /api/runs/{name}/hide`).
* **Playtest mode** `?playtest=ID`: logs clicks, screens, photos, jobs, rounds, errors and an FPS sample every 5 s
  (`/api/telemetry`), and asks the 5 post-play questions in the app (`/api/survey`). Protocol: `report/playtest_protocol.md`;
  analysis: `python scripts/playtest_summary.py`.

## Beta build v0.3 (Assignment 5): Rendering inside the core loop

The secondary pillar (Rendering) now decides Challenge rounds instead of being a separate viewer:

1. **Describe** the secret object without its taboo words → 2. **Generate** 3D Gaussians on a free GPU (MVDream, 500 steps) and get a
*preview* verdict from 8 automatic views → 3. **Photo shoot**: light, frame and photograph the model in the real-time renderer (up to 3 photos) →
4. **Verdict**: the CLIP judge sees *only your photos* (`/api/judge_photos`, ViT-L/14 on the CPU, ~1 s). Win = target ranked first of 20,
points = 100 × its probability; wins become trophies in the **Exhibition**.

* **Lit Gaussian splatting** (`web/splat.js`): per-Gaussian normal = shortest axis, oriented away from the centre, octahedral-packed into the
  spare texel channel; wrap diffuse + Blinn specular + rim in the vertex shader; movable key light.
* **Stage**: gradient backdrop, ground disc and a soft shadow made by projecting Gaussian centres along the light into a blurred opacity grid
  (recomputed only when the light or the model changes). Backdrops: studio dark, studio light, plain white, plain black.
* **Exhibition** (menu): trophies, your models and examples side by side (2–8), turned to face the camera, one depth sort, per-model LOD budget.
* **Stability**: leaving a round mid-shoot keeps the preview verdict; photo judge warmed at server start, size-checked, one judgement per visitor at a time.

Real rounds through the public URL (`scripts/play_rounds.py`, then `scripts/shoot_rounds.py`, which plays the photo shoot in the real UI with
fixed angles: front, ±35°). Target probability per look, same 3 angles (✗ = judge picked another object):

| target | prompt (no taboo words) | auto preview | raw splats, white | studio dark | studio light |
|---|---|---|---|---|---|
| owl | “a round fluffy night bird with big yellow eyes and ear tufts” | 0.76 | 0.80 | 0.97 | 0.93 |
| pineapple | “a spiky tropical fruit with a crown of green leaves” | 0.42 ✗ | 0.36 ✗ | 0.46 ✗ | 0.22 ✗ |
| hamburger | “a grilled beef patty sandwich with lettuce, tomato and cheese in a sesame bun” | 1.00 | 1.00 | 1.00 | 1.00 |
| lighthouse | “a tall red and white striped coastal tower with a lamp room on top” | 0.57 | 0.28 ✗ | 0.69 | 0.79 |
| penguin | “a black and white flightless antarctic bird standing upright” | 0.66 | 0.91 | 0.70 | 0.66 |
| donut | “a pink frosted fried ring pastry with rainbow sprinkles” | 0.99 | 1.00 | 0.94 | 0.86 |

Lighting changes the verdict: the lighthouse loses as raw splats on white (judge: castle) and wins when lit. It is not uniformly better, so the
look is a real choice. Renderer cost (`scripts/bench_beta.py`, headless Chrome WebGL2 on an A100, `evidence/beta_render.csv`):

| setting | Gaussians | FPS (rAF, capped 60) | GPU ms | sort ms |
|---|---|---|---|---|
| single model, raw splats | 220,296 | 61 | 6.9 | 4 |
| single model, studio lighting + stage | 220,296 | 61 | 6.87 | 4 |
| single model x8 replicas, studio | 1,762,368 | 18 | 51.85 | 30 |
| exhibition 4 models, studio | 1,100,201 | 56 | 14.08 | 18 |
| exhibition 8 models, LOD 1.2M | 1,200,000 | 61 | 11.55 | 18 |
| exhibition 8 models, LOD 2.4M | 2,147,257 | 40 | 20.19 | 34 |

Lighting is per Gaussian and costs nothing measurable; every playable setting stays ≥ 30 FPS. Only the A3 stress case (8 replicas stacked on one spot) drops below it.

## Alpha build v0.2 (Assignment 4): the full loop

* **Start state:** main menu with *Create*, *Challenge*, *Gallery*, *How it works* and live GPU availability.
* **Active state:** *Create* (free text-to-3D with a method picker, live optimisation monitor, ETA, Stop) or **Challenge**:
  you get one of 20 secret objects (`configs/challenge.json`) and must describe it **without its taboo words**
  (checked in the browser and on the server). Your prompt is turned into 3D Gaussians on a free GPU.
* **End state:** result screen. A CLIP ViT-L/14 judge looks at 8 rendered views and ranks the 20 objects:
  **win** if your target is ranked first, **loss** otherwise; failures and stops get their own screen. Buttons: *Explore in 3D*,
  *Play again*, *Retry this target*, *Download .ply*, *Main menu*. The session score and streak are shown in the header.
* **Rendering:** viewer modes colour / depth / Gaussian centres, PNG screenshot, PLY download, WebGL context-loss recovery.
* **Stability:** jobs run offline from local weights (`weights/`, HF cache) so they never block on the Hub; a watchdog stops
  silent jobs after 5 min; the server checks which models are available; lost jobs after a server restart are reported.
* Judge accuracy on all 50 existing results whose prompt names a target: **49/50 top-1** (`evidence/judge_eval.csv`).

## Public hosting (anyone can try a prompt)

```bash
bash scripts/serve_public.sh     # server (PUBLIC=1, 127.0.0.1 only) + Cloudflare quick tunnel; prints https://<random>.trycloudflare.com
bash scripts/stop_public.sh      # stop both
```

* **Open access, GPU-bound jobs on all lab servers:** anyone can open the site. The server reads the GPUs of every lab
  server in `HOSTS` (default `corfu,hermes,homer,achilleas,dionysos`; `nvidia-smi` over ssh every 5 s; the repo and the
  conda env are on the shared filesystem) and sends each job to the **best GPU that can fit it**: at least
  `GPU_NEED_MB` free (default 12000; one MVDream job peaks at ~11 GB), not already running one of our jobs, then least
  busy, then the faster model (A100 before RTX A6000), then the most free memory. GPUs may be shared with other
  people's processes; `GPU_MODE=exclusive` restores the old rule (only GPUs with no process of anyone on them). Jobs on
  other servers run over ssh, and stopping a job also stops the remote process. When no GPU can fit a job, jobs wait in
  a FIFO queue. The site shows every server with one square per GPU (can take a job / studio job / full) and which GPU
  the next job goes to; before submitting, visitors see “N GPUs free – starts right away” or “Join queue (#N)”.
  `MAX_PARALLEL=n` caps parallel jobs, `GPUS=corfu:0,3` restricts the pool.
* **Per session:** one job queued *or* running at a time (random id in `sessionStorage`, sent as `X-Studio-Session`);
  when it finishes the session can generate again. No per-IP limits (a class on one campus network is not blocked).
  Prompts ≤ 120 characters plus a word blocklist (`configs/blocklist.txt`), ≤ 500 SDS steps, no mesh export
  (~1 min per job). Queue capped at 20.
* **Community gallery:** every finished visitor model is saved to `results/public/` and listed in the gallery for all
  visitors (tagged “community”), so anyone can render it without re-running; the newest 150 are kept.
  `python scripts/export_static.py --with-community` also bakes them into the static GitHub Pages demo.
* **Owner (admin):** requests from localhost without the tunnel header (e.g. via `ssh -L 8549:127.0.0.1:8549`) keep
  full settings, the CUDA stress test, and are not rate limited.
* The quick-tunnel URL changes whenever the tunnel restarts; it is written to `run/public_url.txt`.

## Improving the algorithm: score-distillation variants (measured)

`scripts/train_logged.py --guidance {sds,csd,nfsd,ism,mvdream}` swaps only the distillation loss; rendering, cameras
and densification stay upstream. CSD / NFSD / ISM are implemented in `scripts/guidance_plus.py` on upstream's frozen
SD 2.1 (with view-dependent prompts); MVDream uses upstream's own multi-view guidance (`configs/text_mv.yaml`,
`MVDream/MVDream sd-v2.1-base-4view`). VSD (ProlificDreamer) was not added: it trains a LoRA during optimisation and
takes hours; ISM (LucidDreamer) is the fast alternative that targets the same over-smoothing/over-saturation issues.

Same 5 prompts, seed 0, 500 steps, one process-free A100 per run (`python scripts/compare_guidance.py`). CLIP score =
ViT-L/14 cosine similarity × 100 between the prompt and 8 views (`evidence/guidance_comparison*.csv`).

| method | CLIP | SDS time | total | peak VRAM | visual verdict (`docs_assets/guidance_grid.png`) |
|---|---|---|---|---|---|
| SDS (upstream, CFG 100) | 26.38 | 47.0 s | 57.5 s | 4.4 GB | blotchy, over-saturated; corgi has a face on its back (Janus) |
| CSD (CFG 100) | 24.65 | 50.6 s | 60.0 s | 4.4 GB | noisy, speckled |
| NFSD (CFG 7.5) | 25.45 | 52.5 s | 62.7 s | 4.4 GB | natural colours but blurry |
| ISM (CFG 7.5) | 25.95 | 107.5 s | 115.0 s | 4.4 GB | Janus fixed on the corgi, off colours |
| **MVDream (CFG 50)** | 25.94 | 90.6 s | 127.2 s | 10.7 GB | **clearly best: coherent 3D, no Janus, sharp textures** → default |

CLIP barely separates the methods (it rewards SDS's saturation), so the choice is made visually. **Step count for MVDream**
(`docs_assets/mvdream_steps.png`): 300 steps 26.37 CLIP / 86 s total (clean, softer), **500 steps sharpest (default and
visitor maximum)**, 800 steps 25.94 / 193 s (over-saturated, objects swell), 1200 steps 23.23 / 283 s (blown out).

![guidance grid](docs_assets/guidance_grid.png)

## Verified results (A100-PCIE-40GB, 500 SDS steps, CFG 100, seed 0)

| prompt | SDS time | total (incl. mesh export) | final #Gaussians | peak VRAM |
|---|---|---|---|---|
| a small red mushroom house | 46.5 s | 122.6 s | 311,695 | 4.35 GB |
| a ripe pineapple | 46.3 s | 103.4 s | 293,427 | 4.81 GB |
| a wooden treasure chest | 46.9 s | 142.4 s | 298,342 | 4.33 GB |
| a cute corgi puppy | 46.7 s | 124.1 s | 312,254 | 4.34 GB |

Source: `results/*/summary.json`, `results/*/training.log` (includes `/usr/bin/time -v`). Gradient norms reaching
position / colour / opacity / scale / rotation are non-zero at every logged step (`results/*/metrics.jsonl`), i.e. the
diffusion guidance is back-propagated through the differentiable rasterizer into all Gaussian parameters.

Known limitations (visible in the outputs): soft/blurry splats and oversaturated, speckled colours typical of SDS with
CFG 100; the corgi shows the multi-face (“Janus”) artefact; no stage-2 mesh refinement was run.

### Stress test — CUDA Gaussian rasterizer (`evidence/performance.csv`)

Forward rendering of the mushroom-house Gaussians along a fixed 360° orbit (120 frames, 10 warm-up frames excluded,
`torch.cuda.synchronize` timing, peak VRAM via `torch.cuda.max_memory_allocated`, GPU 4 of the server, nothing else on it).

| axis | setting | Gaussians | FPS | peak VRAM |
|---|---|---|---|---|
| resolution | 256² | 311,695 | 314.7 | 0.14 GB |
| resolution | 512² | 311,695 | 368.2 | 0.22 GB |
| resolution | 1024² | 311,695 | 175.1 | 0.50 GB |
| resolution | 2048² | 311,695 | 57.8 | 1.50 GB |
| resolution | 4096² | 311,695 | 16.8 | 5.30 GB |
| count (512²) | ×4 clones | 1,246,780 | 144.6 | 0.78 GB |
| count (512²) | ×16 | 4,987,120 | 44.8 | 3.02 GB |
| count (512²) | ×64 | 19,948,480 | 11.7 | 11.97 GB |
| count (512²) | ×128 | 39,896,960 | 5.5 | 23.90 GB |
| count (512²) | ×256 | 79,793,920 | — | **CUDA OOM (failure point)** |

The Assignment 2 viewer target (≥ 30 FPS) is met up to 2048² and up to ~5 M Gaussians. The browser viewer has its own
sweep (×1…×16) in the studio; in headless Chrome on the server it rendered on a GPU shared with another user's job, so
its numbers are reported as indicative only.

## Repository layout

```
server.py                 studio backend (FastAPI): jobs on the GPU, progress, runs, nvidia-smi, photo judging
photo_judge.py            CLIP judge (CPU) for the player's photos (Beta photo shoot)
store.py                  SQLite: Challenge jobs, scored rounds, leaderboard, playtest telemetry and surveys
web/                      studio front-end: index.html, app.js, splat.js (WebGL2 splatting), sort-worker.js, charts.js
scripts/                  setup_env.sh, collect_env.sh, run_text_to_3d.sh, train_logged.py, benchmark_renderer.py,
                          render_turntable.sh, export_static.py, record_demo.py, tts.py, demo_script.py, browser.py
configs/requirements_pinned.txt
evidence/                 environment.txt, setup logs, performance.csv, benchmark.log, debug/ (failed attempts kept),
                          beta_rounds.json, beta_shoot.csv, beta_photos/, beta_render.csv (Assignment 5)
results/<run>/            per-run outputs (large .ply/.obj are git-ignored; compact PLYs ship in docs/)
docs/                     static GitHub Pages build
video/                    demo.mp4, voiceover.wav, timeline.json, record.log
report/                   Assignment_3_Final.pdf, Assignment_4_Alpha.pdf, Assignment_5_Beta.pdf + sources
```

## Credits

DreamGaussian (MIT) © Jiaxiang Tang et al. — https://github.com/dreamgaussian/dreamgaussian · diff-gaussian-rasterization
(Inria/MPII Gaussian Splatting license, research use) · Stable Diffusion 2.1-base (CreativeML Open RAIL++-M) ·
Kokoro-82M TTS (Apache-2.0) used for the synthetic voiceover. AI assistance: Claude Code was used for environment
debugging, the wrapper/benchmark/viewer/studio code and documentation (see report, “AI Utility”).
