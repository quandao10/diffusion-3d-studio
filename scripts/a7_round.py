"""One real Challenge round through the new client, as a public player: prompt -> GPU job (model forming in the viewer,
reload mid-job keeps the Challenge card) -> preview -> photo shoot (fitted camera, crop frame, per-photo verdicts) ->
verdict (better of preview and photos, loss explained). Screenshots in evidence/a7/round_*.png.

  python scripts/a7_round.py http://127.0.0.1:8561 lighthouse "a tall red and white striped coastal tower with a lamp room on top"
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from browser import launch
from playwright.sync_api import sync_playwright

BASE, TARGET, PROMPT = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evidence", "a7")
shot = lambda pg, n: pg.screenshot(path=f"{OUT}/round_{n}.png")
logs = []
with sync_playwright() as p:
    b = launch(p)
    ctx = b.new_context(viewport={"width": 1440, "height": 900}, extra_http_headers={"CF-Connecting-IP": "203.0.113.8"})
    pg = ctx.new_page()
    pg.add_init_script("localStorage.setItem('studio.onboarded', '1'); localStorage.setItem('studio.nick', 'a7-check')")
    pg.on("console", lambda m: m.type == "error" and logs.append(f"console: {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
    dialogs = []
    pg.on("dialog", lambda d: (dialogs.append(d.message), d.accept()))
    pg.goto(BASE + "/")
    pg.wait_for_function("() => window.studio && studio.st.runs.length && studio.viewer.sortedCount > 0", timeout=120000)
    pg.evaluate(f"() => {{ document.querySelector('#menu').hidden = true; studio.enterMode('challenge'); studio.setTarget(studio.st.cfg.challenge.find(t => t.id === '{TARGET}')); }}")
    pg.fill("#prompt", PROMPT)
    pg.click("#go")
    t0 = time.time()
    pg.wait_for_function("() => studio.st.jobId", timeout=30000)
    time.sleep(4); shot(pg, "1_starting")
    pg.wait_for_function("() => /forming/.test(document.querySelector('#formingMsg').textContent)", timeout=300000)
    time.sleep(25); shot(pg, "2_forming")
    # reload mid-job: the Challenge card must come back
    pg.reload()
    pg.wait_for_function("() => window.studio && studio.st.jobId", timeout=120000)
    time.sleep(3)
    after_reload = pg.evaluate("() => [!document.querySelector('#challengeBox').hidden, document.querySelector('#ch-label').textContent, !document.querySelector('#forming').hidden]")
    shot(pg, "3_after_reload")
    pg.wait_for_function("() => !document.querySelector('#result').hidden", timeout=600000)
    gen_s = round(time.time() - t0)
    time.sleep(2); shot(pg, "4_preview")
    preview = pg.evaluate("() => studio.st.round && studio.st.round.auto && [studio.st.round.auto.top[0].label, studio.st.round.auto.target_p]")
    pg.click("#r-shoot")
    time.sleep(4)
    shoot = pg.evaluate("() => [+studio.viewer.cam.r.toFixed(2), !document.querySelector('#cropFrame').hidden, document.querySelector('#shoot').parentElement.className]")
    shot(pg, "5_shoot")
    # photo 1 as opened (fitted, front), photo 2 from the side with the light moved
    pg.click("#snapBtn"); time.sleep(3)
    pg.evaluate("() => { studio.viewer.cam.az += 60; studio.viewer.setLight(-40, 60); }"); time.sleep(1)
    pg.click("#snapBtn")
    pg.wait_for_function("() => studio.st.round.photos.every(p => p.v)", timeout=60000)
    verdicts = pg.evaluate("() => studio.st.round.photos.map(p => p.v && [p.v.top[0].label, p.v.target_p, p.v.win])")
    pg.evaluate("() => document.querySelector('#shoot').scrollIntoView({ block: 'end' })"); time.sleep(0.5)
    shot(pg, "6_photos_judged")
    pg.evaluate("() => window.scrollTo(0, 0)")
    pg.click("#submitShots")
    pg.wait_for_function("() => !document.querySelector('#result').hidden && !studio.st.round", timeout=60000)
    time.sleep(1.5); shot(pg, "7_verdict")
    verdict = pg.evaluate("() => [document.querySelector('#r-banner').textContent, document.querySelector('#r-sub').innerText]")
    b.close()
print(json.dumps(dict(generate_s=gen_s, after_reload=after_reload, preview=preview, shoot=shoot, photo_verdicts=verdicts, verdict=verdict, dialogs=dialogs), indent=1))
print("\n".join(logs) or "no console errors")
