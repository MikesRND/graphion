// Inspect the Selections fixture through the same edge and port controls as the diagram.
import assert from 'node:assert/strict';
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? '/usr/bin/google-chrome',
  args: ['--no-sandbox'],
});
try {
  const page = await browser.newPage();
  await page.goto(process.argv[2]);
  await page.waitForFunction(() => window.spike?.cellByPath.size);
  await page.click('#step');
  await page.waitForFunction(() => window.spike.state().position.tick === 1);

  const values = async (path, count) => {
    await page.click(`#inspector [data-act=probe][data-path="${path}"][data-port=v]:is([data-view=time],[data-view=array])`);
    await page.waitForFunction((n) => window.spike.scopes.at(-1)?.handle.state().points === n, {}, count);
    return page.evaluate(() => {
      const { handle } = window.spike.scopes.at(-1);
      return Array.from({ length: handle.state().points }, (_, index) => handle.addMarker(index).y);
    });
  };
  await page.evaluate(() => {
    const { graph, model } = window.spike;
    const index = model().description.connections.findIndex((wire) => wire.source.port === 'v');
    const cell = Object.values(graph.getDataModel().cells).find((c) => c.value?.kind === 'edge' && c.value.index === index);
    graph.setSelectionCell(cell);
  });
  assert.deepEqual(await values('root/sink', 2), [20, 30]);
  await page.evaluate(() => window.spike.select({ kind: 'port', path: 'root/src', port: 'v' }));
  assert.deepEqual(await values('root/src', 4), [0, 10, 20, 30]);
  console.log('Vector slice and source scope checks passed');
} finally {
  await browser.close();
}
