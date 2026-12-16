"""Checks that no plotted line leaves its axes on the geometric-algebra page (docs/ga/index.html).

The page records, in ``window.GA_AUDIT``, every chart value that falls outside the chart's range
(GA.chart in js/ga.js, and the spectra drawn inside the array and noise scenes). This script opens
each scene in a headless browser, moves every slider over a grid of its range for every choice of
its option buttons, and prints what was recorded: nothing but ``errors []`` means no line clips.

    python docs/guide/scripts/ga/audit_plots.py

Needs playwright with chromium.
"""
import asyncio
import itertools
from pathlib import Path

from playwright.async_api import async_playwright
URL = (Path(__file__).resolve().parents[3] / 'ga' / 'index.html').as_uri()
async def main():
    async with async_playwright() as pw:
        b=await pw.chromium.launch(); pg=await b.new_page(viewport={'width':390,'height':844})
        errs=[]; pg.on('pageerror', lambda e: errs.append(str(e)))
        await pg.add_init_script('window.GA_AUDIT={}')
        await pg.goto(URL); await pg.wait_for_timeout(800)
        ids=await pg.evaluate("Array.from(document.querySelectorAll('section.scene')).map(s=>s.id)")
        out={}
        for sid in ids:
            await pg.evaluate(f"location.hash='#{sid}'"); await pg.wait_for_timeout(500)
            sl=await pg.evaluate(f"""(()=>{{const m={{}};document.querySelectorAll('#{sid} input[type=range][data-bind]').forEach(e=>{{m[e.dataset.bind]=[+e.min,+e.max,+e.step||1]}});return m}})()""")
            segs=await pg.evaluate(f"""Array.from(document.querySelectorAll('#{sid} .segmented, #{sid} [role=radiogroup]')).map(g=>[g.id,Array.from(g.querySelectorAll('button')).map(b=>b.dataset.value||b.textContent.trim())])""")
            names=list(sl); G=5 if len(sl)<4 else 3
            grids=[[sl[n][0]+k*(sl[n][1]-sl[n][0])/(G-1) for k in range(G)] if n!="array-n" else list(range(1,17)) for n in names]
            segopts=[list(range(len(o))) for _,o in segs] or [[0]]
            # every option of each group in turn, the others at their first option (their product grows too fast)
            singles = [tuple(0 for _ in segopts)] + [tuple(k if g == i else 0 for g in range(len(segopts))) for i, o in enumerate(segopts) for k in o[1:]]
            if len(names) >= 3: grids = [[g[0], g[len(g) // 2], g[-1]] if n != 'array-n' else g for n, g in zip(names, grids)]
            for segc in singles:
                for (gid,o),k in zip(segs,segc):
                    await pg.evaluate(f"document.querySelectorAll('#{gid} button')[{k}].click()")
                # a scene with many sliders: each over its range in turn, the others as the page sets them
                if len(names) >= 6:
                    start = [await pg.evaluate(f"""+document.querySelector('#{sid} input[data-bind="{n}"]').value""") for n in names]
                    combos = [tuple(v if i == j else start[j] for j in range(len(names))) for i, g in enumerate(grids) for v in g]
                else:
                    combos = itertools.product(*grids)
                for combo in combos:
                    await pg.evaluate("window.GA_AUDIT={}")
                    for n,v in zip(names,combo):
                        await pg.evaluate(f"""(()=>{{const e=document.querySelector('#{sid} input[data-bind="{n}"]');e.value={v};e.dispatchEvent(new Event('input',{{bubbles:true}}))}})()""")
                    await pg.wait_for_timeout(60)
                    a=await pg.evaluate("window.GA_AUDIT")
                    for k,v in a.items():
                        key=(sid,k)
                        if key not in out or v>out[key][0]: out[key]=(round(v,3),dict(zip(names,combo)),segc)
        # arrays with particles lost, in both detections
        await pg.evaluate("location.hash='#array-bright-mode'"); await pg.wait_for_timeout(400)
        await pg.evaluate("window.GA_AUDIT={}")
        for N in range(2, 17):
            for trial in range(4):
                lost = sorted({(7 * N + 3 * trial + 5 * k) % N for k in range(1 + (N + trial) % max(1, N // 2))})[:N // 2]
                for detect in ('het', 'hom'):
                    await pg.evaluate(f"""(()=>{{const e=document.querySelector('input[data-bind="array-n"]');e.value={N};e.dispatchEvent(new Event('input',{{bubbles:true}}));document.querySelector('#array-detect button[data-value="{detect}"]').click();GA.scenes.array.lose({lost})}})()""")
                    await pg.wait_for_timeout(40)
        for k, v in (await pg.evaluate("window.GA_AUDIT")).items(): out[('array-bright-mode, with losses', k)] = (round(v, 3),)
        for k,v in out.items(): print(k,v)
        print('errors', errs[:3])
        await b.close()
asyncio.run(main())
