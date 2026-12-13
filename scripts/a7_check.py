"""A7 polish checks in headless Chrome against a running server (as a public player, not the owner).

  python scripts/a7_check.py http://127.0.0.1:8561     -> evidence/a7/*.png + printed results
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from browser import launch
from playwright.sync_api import sync_playwright

BASE = sys.argv[1].rstrip("/")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evidence", "a7")
os.makedirs(OUT, exist_ok=True)
# documentation IP so a local server treats the page as a public visitor; through the tunnel Cloudflare sets it (and rejects a client copy)
PLAYER = {"CF-Connecting-IP": "203.0.113.7"} if "127.0.0.1" in BASE or "localhost" in BASE else {}


def page(b, w, h, logs):
    ctx = b.new_context(viewport={"width": w, "height": h}, extra_http_headers=PLAYER, device_scale_factor=1)
    pg = ctx.new_page()
    pg.add_init_script("localStorage.setItem('studio.onboarded', '1'); localStorage.setItem('studio.nick', 'a7-check')")
    pg.on("console", lambda m: m.type == "error" and logs.append(f"console: {m.text}"))
    pg.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
    pg.on("dialog", lambda d: d.accept())
    pg.goto(BASE + "/")
    pg.wait_for_function("() => window.studio && studio.st.runs.length && studio.viewer.sortedCount > 0", timeout=120000)
    time.sleep(1.5)
    return pg


with sync_playwright() as p:
    b = launch(p)
    logs = []
    pg = page(b, 1440, 900, logs)
    res = {}
    # forbidden words, also spelled out; prompt counter
    pg.evaluate("() => { studio.enterMode('challenge'); studio.setTarget(studio.st.cfg.challenge.find(t => t.id === 'fox')); }")
    for txt in ["a small orange F O X with a bushy tail", "a small orange f.o.x", "a F O X", "a small orange animal with a bushy tail"]:
        pg.fill("#prompt", ""); pg.type("#prompt", txt)
        res[txt] = pg.evaluate("() => [!document.querySelector('#tabooWarn').hidden, document.querySelector('#go').disabled, document.querySelector('#go').textContent]")
    pg.fill("#prompt", "a small orange F O X with a bushy tail")
    pg.screenshot(path=f"{OUT}/taboo_warning.png", clip={"x": 0, "y": 60, "width": 380, "height": 520})
    pg.fill("#prompt", "x" * 130)
    res["counter"] = pg.inner_text("#promptCount")
    res["tech_hidden_in_challenge"] = pg.evaluate("() => getComputedStyle(document.querySelector('.row3')).display === 'none'")
    # challenge head: badge and round counter must not overlap
    res["badge_overlap"] = pg.evaluate("""() => { const a = document.querySelector('#ch-tier').getBoundingClientRect(), b = document.querySelector('#ch-round').getBoundingClientRect();
        return !(a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top); }""")
    # camera fit + reset view
    pg.evaluate("() => { studio.viewer.cam.r = 1.0; document.querySelector('#reset').click(); }")
    res["reset_view_r"] = pg.evaluate("() => +studio.viewer.cam.r.toFixed(2)")
    # leaderboard close returns to the game (not the menu)
    pg.evaluate("() => studio.showBoard()"); time.sleep(1); pg.click("#boardClose")
    res["board_close_menu_hidden"] = pg.evaluate("() => document.querySelector('#menu').hidden")
    # worker loading
    res["ply_worker"] = pg.evaluate("() => performance.getEntriesByType('resource').some(e => /ply-worker\\.js/.test(e.name))")
    pg.screenshot(path=f"{OUT}/desktop_challenge.png")
    pg.context.close()

    # phone: no sideways scrolling
    pg = page(b, 390, 844, logs)
    pg.evaluate("() => { document.querySelector('#menu').hidden = true; studio.enterMode('challenge'); }")
    time.sleep(1)
    res["phone_scrollWidth"] = pg.evaluate("() => [document.documentElement.scrollWidth, innerWidth]")
    res["phone_wide_elements"] = pg.evaluate("""() => [...document.querySelectorAll('body *')].filter(e => { const r = e.getBoundingClientRect(); return r.right > innerWidth + 1 && r.width > 0 && getComputedStyle(e).position !== 'fixed'; })
        .slice(0, 8).map(e => `${e.tagName.toLowerCase()}#${e.id}.${String(e.className).slice(0, 30)} ${Math.round(e.getBoundingClientRect().right)}`)""")
    pg.screenshot(path=f"{OUT}/phone_challenge.png", full_page=False)
    pg.context.close()
    b.close()
print(json.dumps(res, indent=1))
print("\n".join(logs) or "no console errors")
