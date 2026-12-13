"""Record the final demo video (A7, v1.0) from the live studio as a public player, same capture/assembly as record_demo.py.
One uninterrupted Challenge round (START menu -> describe -> GPU job -> photo shoot -> verdict END -> leaderboard), then
the technical breakdown of both pillars. Only the GPU wait is fast-forwarded (x6) and it is labelled on screen.

  SCRIPT=demo_script3 VIDEO_DIR=video_v3 python scripts/tts.py      (tts env)
  STUDIO_URL=https://<live>/ python scripts/record_demo3.py         (dreamgaussian env) -> video_v3/demo.mp4
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_demo as R
from browser import launch
from demo_script3 import CHEAT, PROMPT, SCENES, TARGET
from playwright.sync_api import sync_playwright

ROOT = R.ROOT
R.VID = os.path.join(ROOT, "video_v3")
R.FRAMES = os.path.join(R.VID, "frames")
R.AUDIO = os.path.join(R.VID, "audio")
R.FF = 6.0
R.scenes = {s["id"]: s for s in SCENES}
R.dur = json.load(open(os.path.join(R.AUDIO, "durations.json")))
URL = os.environ.get("STUDIO_URL", "http://127.0.0.1:8561/")
PLAYER = {"CF-Connecting-IP": "203.0.113.9"} if "127.0.0.1" in URL else {}   # local test server: still the public player view


def slider(pg, sel, value):
    pg.evaluate("([s, v]) => { const e = document.querySelector(s); e.value = v; e.dispatchEvent(new Event('input')); }", [sel, value])


def main():
    with sync_playwright() as p:
        browser = launch(p)
        ctx = browser.new_context(viewport={"width": 1600, "height": 900}, device_scale_factor=1.2, extra_http_headers=PLAYER)
        pg = ctx.new_page()
        pg.add_init_script("localStorage.setItem('studio.onboarded', '1'); localStorage.setItem('studio.nick', 'Quan'); localStorage.setItem('studio.mute', '1')")
        pg.on("dialog", lambda d: d.accept())
        pg.goto(URL)
        pg.wait_for_function("() => window.studio && studio.st.runs.length && studio.viewer.sortedCount > 0 && studio.st.lastQ", timeout=120000)
        rec = R.Recorder(pg)
        rec.start()
        rec.wait(0.8)

        # START: menu
        end = rec.scene("menu")
        pg.hover("#menu .mode[data-go=challenge]")
        rec.until(end)

        # Challenge: secret target, spelled-out cheat is caught
        pg.click("#menu .mode[data-go=challenge]")
        pg.evaluate(f"() => studio.setTarget(studio.st.cfg.challenge.find(t => t.id === '{TARGET}'))")
        end = rec.scene("challenge")
        rec.wait(1.5)
        pg.click("#prompt"); pg.keyboard.type(CHEAT, delay=90)
        pg.evaluate("() => studio.flash('#tabooWarn')")
        rec.wait(2.5)
        pg.fill("#prompt", "")
        rec.until(end)

        # describe it, submit
        end = rec.scene("submit")
        pg.keyboard.type(PROMPT, delay=45)
        rec.wait(0.6)
        pg.evaluate("() => studio.flash('#servers')")
        rec.wait(1.5)
        pg.click("#go")
        rec.until(end)

        # the model forms in the viewer (fast-forwarded, labelled)
        t0 = rec.now()
        rec.scene("forming")
        pg.wait_for_function("() => !document.querySelector('#result').hidden", timeout=900000)
        rec.ff.append((t0, rec.now()))
        rec.wait(0.5)

        # preview verdict
        rec.until(rec.scene("preview"))

        # photo shoot: fitted camera, crop frame, light, photos judged one by one
        pg.click("#r-shoot")
        end = rec.scene("shoot")
        rec.wait(2.5)
        box = pg.locator("#gl").bounding_box()
        R.drag(pg, rec, box, -60, 0)
        for v in range(35, -45, -8):
            slider(pg, "#lightAz", v); rec.wait(0.08)
        rec.wait(0.5)
        pg.click("#snapBtn")
        rec.wait(1.5)
        R.drag(pg, rec, box, 140, -20)
        slider(pg, "#lightEl", 65)
        rec.wait(0.6)
        pg.click("#snapBtn")
        pg.wait_for_function("() => studio.st.round && studio.st.round.photos.every(p => p.v)", timeout=60000)
        rec.until(end)

        # END: verdict
        pg.click("#submitShots")
        pg.wait_for_function("() => !document.querySelector('#result').hidden && !studio.st.round", timeout=60000)
        rec.until(rec.scene("verdict"))

        # leaderboard
        pg.click("#r-menu")
        rec.wait(0.8)
        pg.click("#menu .mode[data-go=board]")
        rec.until(rec.scene("board"))
        pg.click("#boardClose")
        rec.wait(0.5)

        # Pillar 1: generation (snapshot scrubber + monitor, then the measured guidance comparison)
        end = rec.scene("pillar1")
        R.smooth_scroll(pg, ".viewer", rec)
        pg.evaluate("() => { studio.flash('.strip'); studio.flash('.monitor'); }")
        n = pg.evaluate("() => +document.querySelector('#scrub').max")
        for i in range(0, n + 1):
            pg.evaluate(f"() => {{ const s = document.querySelector('#scrub'); s.value = {i}; s.oninput(); }}"); rec.wait(0.35)
        rec.wait(1.0)
        R.smooth_scroll(pg, ".algo figure:last-of-type", rec, "center")
        rec.until(end)

        # Pillar 2: rendering (Gaussian centres, splat scale, lighting on/off, light sweep)
        R.smooth_scroll(pg, ".viewer", rec)
        end = rec.scene("pillar2")
        pg.select_option("#rmode", "2"); rec.wait(2.5)
        pg.select_option("#rmode", "0")
        for v in [1, 0.8, 0.6, 0.4, 0.25, 0.4, 0.6, 0.8, 1]:
            slider(pg, "#scalemod", v); rec.wait(0.25)
        pg.click("#studioLook"); rec.wait(1.8)
        pg.click("#studioLook"); rec.wait(0.8)
        for v in range(35, 200, 8):
            slider(pg, "#lightAz", v if v <= 180 else v - 360); rec.wait(0.06)
        rec.until(end)

        # Exhibition with LOD
        pg.evaluate("() => studio.showMenu()")
        rec.wait(0.6)
        pg.click("#menu .mode[data-go=exhibit]")
        end = rec.scene("exhibit")
        rec.wait(3)
        pg.evaluate("() => { studio.viewer.autoRotate = 12; studio.flash('#hud'); }")
        rec.until(end)

        # A7 polish + outro
        rec.until(rec.scene("polish"))
        pg.evaluate("() => studio.showMenu()")
        rec.until(rec.scene("outro"))
        rec.wait(1.0)
        pg.evaluate("() => studio.caption('')")
        rec.wait(0.8)
        rec.stop()
        rec.wait(0.5)
        browser.close()
    R.assemble(rec)


if __name__ == "__main__":
    main()
