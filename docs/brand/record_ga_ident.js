// Frames of the |levisim> -> |g∧a> ident (docs/ga/brand/ga_ident_{light,dark}.svg), 30 ms apart over its
// 7 s loop, for docs/_static/brand/idents/ga_ident_{light,dark}.gif. From the repo root, with Playwright:
//   node docs/brand/record_ga_ident.js && python docs/brand/make_ga_logo.py --gif
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const b = await chromium.launch();
  for (const tone of ['light', 'dark']) {
    const svg = fs.readFileSync(`docs/ga/brand/ga_ident_${tone}.svg`, 'utf8');
    const bg = tone === 'dark' ? '#0b0f16' : '#f4f2ec';
    const p = await b.newPage({ viewport: { width: 560, height: 316 } });
    await p.setContent(`<html><body style="margin:0;background:${bg};display:flex;align-items:center;justify-content:center;height:316px;overflow:hidden"><div style="width:440px">${svg.replace(/width="[^"]*" height="[^"]*"/, 'width="440"')}</div></body></html>`);
    await p.waitForTimeout(300);
    await p.evaluate(() => document.getAnimations().forEach(a => a.pause()));
    fs.mkdirSync(`build/ga_ident/${tone}`, { recursive: true });
    let k = 0;
    for (let t = 0; t < 7000; t += 30, k++) {
      await p.evaluate((t) => document.getAnimations().forEach(a => { a.currentTime = t; }), t);
      await p.screenshot({ path: `build/ga_ident/${tone}/${String(k).padStart(3, '0')}.png` });
    }
    await p.close();
  }
  await b.close();
})();
