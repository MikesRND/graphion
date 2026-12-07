// The same feature model viewed through the live adapter and a script-owned loop.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const [url, mode] = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? '/usr/bin/google-chrome',
  args: ['--no-sandbox'],
});
try {
  const page = await browser.newPage();
  await page.goto(url);
  await page.waitForFunction(() => window.spike?.cellByPath.size);
  assert.equal(await page.$eval('#step', (button) => button.hidden), mode === 'host');
  if (mode === 'live') {
    await page.click('#step');
    await page.waitForFunction(() => window.spike.state().position.tick === 1);
  }
  await page.evaluate(() => window.spike.select({ kind: 'port', path: 'root/rectifier', port: 'scores' }));
  const row = '#inspector [data-act=probe][data-path="root/rectifier"][data-port=scores]';
  assert.ok(await page.$(`${row}[data-view=spectrum]`));
  const producer = await page.$eval('#inspector [data-act=reveal]', (button) => button.textContent);
  assert.equal(producer, 'root/linear.scores');
  await page.click(`${row}[data-view=array]`);
  await page.waitForFunction(() => window.spike.scopes.at(-1)?.handle.state().points === 2);
  if (mode === 'live') {
    const scores = await page.evaluate(() => {
      const { handle } = window.spike.scopes.at(-1);
      return [handle.addMarker(0).y, handle.addMarker(1).y];
    });
    assert.deepEqual(scores, [7, -3]);
  } else {
    // The host alternates two feature vectors. Inspect both publications and their evidence.
    for (const expected of [-3, 1]) {
      await page.waitForFunction((score) => {
        const { handle, meta } = window.spike.scopes.at(-1);
        return meta?.stamp === null && handle.addMarker(1).y === score;
      }, {}, expected);
    }
  }
  console.log(`Feature scores in ${mode} mode passed`);
} finally {
  await browser.close();
}
