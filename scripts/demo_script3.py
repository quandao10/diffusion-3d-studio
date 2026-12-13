"""Scenes of the final demo video (A7, v1.0): caption (title, sub) + voiceover. Used by tts.py (SCRIPT=demo_script3)
and record_demo3.py. Only the GPU wait is fast-forwarded, and it is labelled on screen."""
import csv, os

TARGET = "lighthouse"
PROMPT = "a tall red and white striped coastal tower with a lamp room on top"
CHEAT = "a L I G H T H O U S E"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _hitch(label, action):
    try:
        rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "evidence", f"a7_hitches_{label}.csv"))) if r["action"] == action]
        return round(max(float(r["max_frame_ms"]) for r in rows))
    except (FileNotFoundError, ValueError):
        return None


B_OPEN, A_OPEN = _hitch("before", "open_model"), _hitch("after", "open_model")
B_EXH, A_EXH = _hitch("before", "exhibition"), _hitch("after", "exhibition")

SCENES = [
    dict(id="menu",
         title="Diffusion 3D Studio · final release v1.0",
         sub="CS 549 · describe a secret object → a diffusion model builds it in 3D → an AI judge guesses it",
         say="This is Diffusion 3D Studio, my CS 549 project, in its final release. You describe a secret object, "
             "a diffusion model builds it in 3D in about two minutes, and an AI judge tries to guess what it is."),
    dict(id="challenge",
         title="START → Challenge: make the judge see a lighthouse, without saying it",
         sub="forbidden words are checked in the browser and on the server, also when spelled out",
         say="I start a Challenge. My secret object is a lighthouse, and I can't use the words lighthouse or beacon. "
             "Spelling it out letter by letter is caught too, so I describe it instead."),
    dict(id="submit",
         title=f"Prompt: “{PROMPT}”",
         sub="the server watches the GPUs of 5 lab servers and starts the job on the best one with enough free memory",
         say="When I press generate, the server picks the best free GPU across our five lab servers and starts the job right away."),
    dict(id="forming",
         title="Your model is forming: front, side, back, side   ⏩ fast-forward ×6",
         sub="500 steps of multi-view score distillation (MVDream) into 200,000–250,000 3D Gaussians",
         say="While it trains, the viewer shows the model forming from four sides. This part is sped up six times. "
             "Five hundred steps take about two minutes."),
    dict(id="preview",
         title="Model ready · preview verdict from 8 automatic camera views",
         sub="CLIP ViT-L/14 picks 1 of 40 objects; the preview is a safety net, not the final word",
         say="When it's done, the judge looks at eight automatic views. That's only a preview."),
    dict(id="shoot",
         title="Photo shoot: frame it, light it, take up to 3 photos",
         sub="the camera opens fitted to the model · the square is exactly what the judge sees · each photo is judged at once",
         say="Now the photo shoot. The camera opens framed on the model, and the square shows exactly what the judge will see. "
             "I turn it, move the light, and every photo gets the judge's guess right away."),
    dict(id="verdict",
         title="END: the verdict · points = confidence × difficulty",
         sub="the round keeps the better of the preview and the photos, so photos can only help",
         say="I send my photos. The round keeps whichever is better, the preview or my photos, so taking photos can never "
             "hurt. Points depend on the judge's confidence and the difficulty, and they go on the leaderboard."),
    dict(id="board",
         title="Leaderboard · rounds are scored on the server",
         sub="nickname, points, wins and rounds persist in SQLite; the browser never sends a score",
         say="Rounds are scored on the server, so the leaderboard can't be faked from the browser."),
    dict(id="pillar1",
         title="Pillar 1 · Procedural generation: text → 3D with score distillation",
         sub="render → add noise → frozen diffusion model predicts it → gradient into every Gaussian · MVDream fixes the two-faced Janus problem",
         say="Now the technical side. Pillar one is generation. Every step renders the Gaussians, adds noise, and a frozen "
             "diffusion model predicts that noise. The difference becomes a gradient into every Gaussian. "
             "Plain Stable Diffusion gives two-faced objects, so I use MVDream, which scores four views together. "
             "Five hundred steps was the measured sweet spot."),
    dict(id="pillar2",
         title="Pillar 2 · Rendering: my own WebGL2 Gaussian splat renderer",
         sub="EWA projection per splat · depth sort in a Web Worker · lighting from each splat's shortest axis · soft ground shadow",
         say="Pillar two is rendering, in my own WebGL renderer. Each splat is a small 3D blob, projected and blended back to front "
             "after a depth sort in a worker. Splats have no normals, so I use each splat's shortest axis as one. "
             "That gives real lighting and a soft shadow, which also helps the judge."),
    dict(id="exhibit",
         title="Exhibition: 4 models on one stage with level of detail",
         sub="each model keeps its most opaque splats within a shared budget · 29–56 FPS measured with 1.1 million splats",
         say="The exhibition puts your models on one stage. A splat budget with level of detail keeps it smooth."),
    dict(id="polish",
         title="Final release: fixed what play-testers reported",
         sub=(f"model loading moved to a Web Worker: longest frame {B_OPEN} → {A_OPEN} ms · exhibition {B_EXH} → {A_EXH} ms"
              if A_OPEN else "model loading moved to a Web Worker"),
         say="For the final release I fixed what play-testers reported: the photo shoot no longer hides the model, photos can only "
             "help, and loading a model no longer freezes the page, because parsing now runs in a background worker."),
    dict(id="outro",
         title="Play it · read the code",
         sub="live studio + GitHub repo + static build: links in the report",
         say="It's live on our lab servers, and the code is on GitHub. Thanks for watching."),
]
