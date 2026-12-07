// The same feature model viewed through the live adapter and a script-owned loop.
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import puppeteer from 'puppeteer-core';

const [url, mode, bookmarkFile] = process.argv.slice(2);
const observedHost = mode === 'observed-host';
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? '/usr/bin/google-chrome',
  args: ['--no-sandbox'],
});
try {
  const page = await browser.newPage();
  await page.goto(url);
  await page.waitForFunction(() => window.spike?.cellByPath.size);
  for (const id of ['step', 'run', 'stepcall', 'tracebtn']) {
    assert.equal(await page.$eval(`#${id}`, (button) => button.hidden), mode !== 'live');
  }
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
      await page.waitForFunction((score, observed) => {
        const { handle, meta } = window.spike.scopes.at(-1);
        const stamp = observed ? window.spike.state().position.tick : null;
        return meta?.stamp === stamp && handle.addMarker(1).y === score;
      }, {}, expected, observedHost);
    }
  }
  await page.evaluate(() => window.spike.select({ kind: 'port', path: 'root/review', port: 'margin' }));
  await page.click('#inspector [data-act=probe][data-port=margin][data-view=array]');
  await page.waitForFunction(() => window.spike.scopes.at(-1)?.meta?.key);
  const definition = await page.evaluate(() => window.spike.scopes.at(-1).definition);
  assert.deepEqual(definition, { module: 'spikes.inspection.feature_scores', qualname: 'Margin' });

  if (mode === 'live') {
    assert.equal(await page.$eval('#trace-total', (el) => el.textContent), 'not observed');
    await page.click('#tracebtn');
    await page.waitForFunction(() => window.spike.state().position.trace);
    for (const [tick, stamp, calls] of [[2, 1, 'not called'], [3, 3, 'run ·']]) {
      await page.click('#step');
      await page.waitForFunction((tick) => window.spike.state().position.tick === tick, {}, tick);
      assert.equal(await page.evaluate(() => window.spike.scopes.at(-1).meta.stamp), stamp);
      assert.ok((await page.$eval('#live', (el) => el.textContent)).includes(calls));
    }
  } else {
    // The block's own counter is independent ground truth. An even iteration holds its last
    // value, an odd one recomputes it. Only the observed host can explain the identical bytes.
    for (const parity of [0, 1]) {
      await page.waitForFunction((parity, observed) => {
        const tick = window.spike.state().position.tick;
        const scope = window.spike.scopes.at(-1);
        const counter = Array.from(document.querySelectorAll('#live tr')).find((row) =>
          row.cells[0].textContent === 'state evaluations')?.cells[1].textContent;
        const produced = parity === 1;
        const lastProduction = produced ? tick : tick - 1;
        const stamp = observed ? lastProduction : null;
        const calls = observed ? (produced ? 'run ·' : 'not called') : 'not observed';
        return tick > 2 && tick % 2 === parity && counter === String(Math.ceil(tick / 2))
          && document.querySelector('#live').textContent.includes(calls)
          && scope.meta?.stamp === stamp && scope.handle.addMarker(0).y === 7
          && scope.stats.textContent.includes(observed ? (produced ? '· fresh' : '· stale') : 'tick unknown');
      }, {}, parity, observedHost);
    }
    const footer = await page.$eval('#trace-total', (el) => el.textContent);
    assert.match(footer, observedHost ? /calls/ : /not observed/);
    assert.equal(!!await page.$('#live h3 .tag'), observedHost);
  }
  if (mode === 'live') {
    const bookmark = await page.$eval('#scopes .scope:first-child a.pop', (anchor) => anchor.href);
    await writeFile(bookmarkFile, bookmark);
  } else {
    const popout = await browser.newPage();
    await popout.goto(await readFile(bookmarkFile, 'utf8'));
    await popout.waitForFunction(() => window.popout?.state().meta?.key);
    assert.equal(await popout.evaluate(() => window.popout.handle.addMarker(0).y), 7);
    await popout.close();
  }
  console.log(`Feature scores in ${mode} mode passed`);
} finally {
  await browser.close();
}
