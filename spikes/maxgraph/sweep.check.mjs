// Browser check of the read-only inspector on the BER sweep, run from the repository root:
//
//   node spikes/maxgraph/sweep.check.mjs <port> <screenshot-dir>
//
// It starts the server in sweep mode itself, because one case restarts it under an open page.
// The sweep is sized so each BPSK point lasts a few seconds: long enough to watch a point
// replace another, short enough that the whole sweep ends within the check.
import { spawn } from 'node:child_process';
import puppeteer from 'puppeteer-core';

const [port = '8792', outDir = 'spikes/maxgraph/screenshots'] = process.argv.slice(2);
const origin = `http://127.0.0.1:${port}`;
const SWEEP = ['--sweep', '--start', '0', '--stop', '2', '--step', '1', '--error-target', '1e9', '--bit-cap', '12000000'];

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const settle = (ms = 300) => new Promise((r) => setTimeout(r, ms));
// Durations come from performance.now(); the wall clock can step backwards on this machine.
const until = async (condition, ms = 5000) => {
  const deadline = performance.now() + ms;
  while (performance.now() < deadline) {
    if (await condition()) return true;
    await settle(50);
  }
  return false;
};

let server = null;
// Start the server; wait until it has attached a model, or with `attached` false only until it answers.
async function serve(extra = [], attached = true) {
  // Its own process group, so stopping it stops the Python process uv started, too.
  server = spawn('uv', ['run', '--locked', 'python', '-m', 'spikes.inspection.server', '--port', port, ...SWEEP, ...extra], { detached: true, stdio: 'ignore' });
  const up = await until(async () => {
    const reply = await fetch(`${origin}/api/document`).catch(() => null);
    return attached ? reply?.ok && !!(await reply.json()).attachment : !!reply;
  }, 20000);
  if (!up) throw new Error(`the sweep server did not ${attached ? 'attach a model' : 'start'}`);
}
async function stop() {
  if (!server) return;
  const exited = new Promise((resolve) => server.once('exit', resolve));
  process.kill(-server.pid, 'SIGTERM');
  await exited;
  server = null;
}

const problems = [];
let browser;
try {
  // The sweep starts two seconds after the server, so the page opens before anything is attached.
  await serve(['--delay', '2'], false);
  browser = await puppeteer.launch({
    executablePath: process.env.CHROME ?? '/usr/bin/google-chrome',
    headless: true,
    args: ['--no-sandbox', '--window-size=1700,1000'],
  });
  const page = await browser.newPage();
  await page.setViewport({ width: 1700, height: 1000 });
  page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`));
  await page.goto(`${origin}/`, { waitUntil: 'load' });
  const text = (selector) => page.$eval(selector, (e) => e.textContent).catch(() => '');
  const hidden = (selector) => page.$eval(selector, (e) => e.hidden);
  const waited = await until(async () => /waiting: .*not attached/.test(await text('#status')), 3000);
  const waitingText = await text('#status');
  await page.waitForFunction(() => window.spike && window.spike.cellByPath.size > 0, { timeout: 15000 });
  report('a page opened before the host attaches anything waits, says so, and then draws the model', waited, waitingText);

  // ------------------------------------------------------------ read-only
  const controls = await Promise.all(['#run', '#step', '#reset', '#stepcall', '#tracebtn', '#record', '#seek'].map(hidden));
  report('a host-driven model is labelled read-only and offers no execution controls', controls.every(Boolean) && /host-driven, read-only/.test(await text('#subtitle')), await text('#subtitle'));
  const shown = await page.evaluate(() => window.spike.client.attachment);
  const advance = (attachment) => fetch(`${origin}/api/advance`, { method: 'POST', body: JSON.stringify({ mode: 'tick', probes: [], inspect: null, attachment }) });
  const refused = await advance(shown);
  const unnamed = await advance(undefined);
  report(
    'the protocol refuses to drive it, and refuses a change naming no attachment before that',
    refused.status === 400 && /read-only/.test((await refused.json()).error) && unnamed.status === 409 && (await unnamed.json()).stale === true,
  );
  report('the position names the sweep point', /^BPSK 0 dB · tick/.test(await text('#ticks')), await text('#ticks'));

  // With no scope open, the plot inside a block is the whole display, and it should follow the host's
  // publications (about ten a second) rather than the 5 Hz preview pace. Draws are counted on one
  // canvas; a point replaced mid-measurement only shortens the run, so the rate is over the drawn span.
  const mapperPlotted = () => page.evaluate(() => !!window.spike.labels.get('root/mapper')?.canvas);
  await page.evaluate(() => window.spike.select({ kind: 'block', path: 'root/mapper' }));
  await page.click('[data-act=inblock][data-port="y"]');
  await until(mapperPlotted);
  const cadence = await page.$eval('.blk-plot', async (canvas) => {
    const times = [];
    const observer = new MutationObserver(() => times.push(performance.now()));
    observer.observe(canvas, { attributes: true, attributeFilter: ['title'] });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    observer.disconnect();
    const gaps = times.slice(1).map((at, i) => at - times[i]).sort((a, b) => a - b);
    const span = times.length > 1 ? (times.at(-1) - times[0]) / 1000 : 0;
    return { draws: times.length, perSecond: span ? (times.length - 1) / span : 0, p95: gaps[Math.ceil(0.95 * gaps.length) - 1] ?? Infinity };
  });
  report(
    "a lone plot inside a block follows the host's publications",
    cadence.draws >= 6 && cadence.perSecond >= 8 && cadence.p95 < 160,
    `${cadence.draws} draws, ${cadence.perSecond.toFixed(1)}/s, 95th percentile gap ${Math.round(cadence.p95)} ms`,
  );
  // Take it away again; the user chooses it afresh later, to check that a choice survives a new point.
  await page.click('[data-act=inblock][data-port="y"]');
  await until(async () => !(await mapperPlotted()));

  // ---------------------------------------------------- scopes and pop-out
  const probe = async (path, port, view) => {
    await page.evaluate((path) => window.spike.select({ kind: 'block', path }), path);
    await page.waitForSelector(`[data-act=probe][data-port="${port}"][data-view="${view}"]`);
    await page.click(`[data-act=probe][data-port="${port}"][data-view="${view}"]`);
  };
  const mainScope = (path, port) =>
    page.evaluate(
      (path, port) => {
        const s = window.spike.scopes.find((x) => x.probe.path === path && x.probe.port === port);
        if (!s) return null;
        const model = window.spike.model();
        return { meta: s.meta, unavailable: s.unavailable ?? null, away: !!s.away, state: s.handle.state(), rate: model.facts[path]?.ports[port]?.rate?.hz ?? null, stats: s.stats.textContent };
      },
      path,
      port,
    );
  await probe('root/prbs', 'y', 'time');
  await probe('root/mapper', 'y', 'time');
  const drawn = await until(async () => (await mainScope('root/mapper', 'y'))?.meta?.total > 0 && (await mainScope('root/prbs', 'y'))?.meta?.total > 0);
  report('scopes on prbs.y and mapper.y draw the sweep', drawn);

  // A configuration plot: the BPSK constellation has two points.
  await page.evaluate(() => window.spike.select({ kind: 'block', path: 'root' }));
  await page.waitForSelector('[data-act=value][data-name="constellation"]');
  await page.click('[data-act=value][data-name="constellation"]');
  const valueHead = () => page.evaluate(() => [...document.querySelectorAll('#scopes .scope .head span')].filter((e) => e.textContent.includes('root.constellation')).map((e) => e.textContent));
  await until(async () => (await valueHead()).some((t) => /\[2\]/.test(t)));
  const bpskValue = await valueHead();

  const opened = browser.waitForTarget((t) => t.url().includes('scope.html'));
  await page.evaluate(() => {
    const card = window.spike.scopes.find((s) => s.probe.path === 'root/prbs').card;
    card.querySelector('a.pop').click();
  });
  const pop = await (await opened).page();
  pop.on('pageerror', (e) => problems.push(`pop-out pageerror: ${e.message}`));
  await pop.waitForFunction(() => window.popout && window.popout.state().meta, { timeout: 10000 });
  const popState = () => pop.evaluate(() => ({ ...window.popout.state(), handle: window.popout.handle.state() }));
  report('prbs.y is popped out and draws in its own window', (await mainScope('root/prbs', 'y')).away && (await popState()).meta.total > 0);

  // Zoom one scope and put a marker on the other; a point with the same axes keeps both.
  await page.evaluate(() => window.spike.scopes.find((s) => s.probe.path === 'root/mapper').handle.setX(0, 1e-4));
  await pop.evaluate(() => window.popout.handle.addMarker(1e-4));
  // A plot the user chose to draw inside a block.
  await page.evaluate(() => window.spike.select({ kind: 'block', path: 'root/mapper' }));
  await page.click('[data-act=inblock][data-port="y"]');
  const plotted = () => page.evaluate(() => !!window.spike.labels.get('root/mapper')?.canvas);
  await until(plotted);

  // ------------------------------------------------ a response held in flight
  const attachment = () => page.evaluate(() => window.spike.client.attachment);
  // Each window asks for its own probes, as its own poll would, and keeps the answer instead of applying it.
  const hold = (target, probes) =>
    target.evaluate(async (probes) => {
      const client = (window.spike ?? window.popout).client;
      const reply = await fetch('/api/observe', { method: 'POST', body: JSON.stringify({ probes, inspect: null, since: null, attachment: client.attachment }) });
      window.held = await reply.arrayBuffer();
      const length = new DataView(window.held).getUint32(0, true);
      return JSON.parse(new TextDecoder().decode(new Uint8Array(window.held, 4, length))).attachment;
    }, probes);
  const a = await attachment();
  const heldMain = await hold(page, [{ id: 's1', path: 'root/mapper', port: 'y', channel: 0 }]);
  const heldPop = await hold(pop, [{ id: 'scope', path: 'root/prbs', port: 'y', channel: 0 }]);
  report('a response from point A is held in each window', heldMain === a && heldPop === a, a);
  const both = await until(
    async () => (await attachment()) !== a && (await pop.evaluate(() => window.popout.state().attachment)) !== a && (await popState()).meta && (await mainScope('root/mapper', 'y')).meta,
    10000,
  );
  const b = await attachment();
  report('both windows rebind to point B', both && (await pop.evaluate(() => window.popout.state().attachment)) === b, `${a} → ${b}`);
  // Delivering A applies nothing; each window keeps B's frame, and the document it fetches is B's (or later).
  const deliver = (target) =>
    target.evaluate(() => {
      const scope = window.spike ? window.spike.scopes.find((s) => s.probe.path === 'root/mapper') : null;
      const meta = () => JSON.stringify(scope ? scope.meta : window.popout.state().meta);
      const client = (window.spike ?? window.popout).client;
      const before = { attachment: client.attachment, serial: client.serial, meta: meta() };
      const applied = client.receive(window.held);
      return { applied, before, after: { attachment: client.attachment, serial: client.serial, meta: meta() } };
    });
  const deliveredMain = await deliver(page);
  const deliveredPop = await deliver(pop);
  const kept = (d) => d.applied === null && JSON.stringify(d.before) === JSON.stringify(d.after);
  report("A's late response is discarded in both windows, keeping B's metadata and samples", kept(deliveredMain) && kept(deliveredPop));
  await settle(500);
  const after = [await attachment(), await pop.evaluate(() => window.popout.state().attachment)];
  report('neither window goes back to A', after.every((id) => id !== a) && (await popState()).meta?.total > 0, after.join(' '));
  const sameAxes = (await mainScope('root/mapper', 'y')).state.zoomed && (await popState()).handle.markers.length === 1;
  report('a point with the same axes keeps zoom and markers', sameAxes);
  report('a plot chosen inside a block stays across a compatible point', await plotted());

  // A replacement between the click on "pop out" and the window's first document request.
  await page.evaluate(() => {
    const open = window.open;
    window.open = (url, name, features) => {
      // The window opens at once, as the page asked; what it shows loads when the check says.
      const opened = open.call(window, 'about:blank', name, features);
      window.deferred = () => opened.location.assign(new URL(url, location.href).href);
      return opened;
    };
  });
  await probe('root/rx', 'y', 'time');
  await until(async () => (await mainScope('root/rx', 'y'))?.meta);
  const clicked = { attachment: await attachment(), definition: await page.evaluate(() => window.spike.model().description.blocks.find((b) => b.path === 'root/rx').definition) };
  await page.evaluate(() => window.spike.scopes.find((s) => s.probe.path === 'root/rx').card.querySelector('a.pop').click());
  await until(async () => (await attachment()) !== clicked.attachment, 10000);
  const target = browser.waitForTarget((t) => t.url().includes('scope.html?path=root%2Frx'));
  await page.evaluate(() => window.deferred());
  const deferred = await (await target).page();
  deferred.on('pageerror', (e) => problems.push(`deferred pop-out pageerror: ${e.message}`));
  await deferred.waitForFunction(() => window.popout && window.popout.state().meta, { timeout: 10000 });
  const reopened = await deferred.evaluate(() => window.popout.state());
  report(
    'a pop-out whose first document is of a newer point rebinds by the definition that was clicked',
    reopened.attachment !== clicked.attachment &&
      reopened.definition.qualname === clicked.definition.qualname &&
      reopened.definition.module === clicked.definition.module &&
      reopened.unavailable === null &&
      reopened.meta.total > 0,
    `${clicked.attachment} → ${reopened.attachment}, ${reopened.definition.qualname}`,
  );
  await deferred.close();
  const other = await browser.newPage();
  await other.goto(`${origin}/scope.html?${new URLSearchParams({ path: 'root/rx', port: 'y', view: 'time', module: clicked.definition.module, qualname: 'SomethingElse' })}`);
  await other.waitForFunction(() => window.popout && window.popout.state().unavailable, { timeout: 10000 });
  const mismatch = await other.evaluate(() => window.popout.state());
  report('a pop-out opened on another definition says it is unavailable and asks for nothing', /not a SomethingElse/.test(mismatch.unavailable) && !mismatch.meta, mismatch.unavailable);
  await other.close();

  // ----------------------------------------------------------- BPSK to QPSK
  const bpsk = { prbs: await popState(), mapper: await mainScope('root/mapper', 'y') };
  const qpsk = await until(async () => /^QPSK/.test(await text('#ticks')) && (await mainScope('root/mapper', 'y')).meta?.total > 0 && (await popState()).meta?.total > 0, 20000);
  const q = { prbs: await popState(), mapper: await mainScope('root/mapper', 'y') };
  report('the sweep moves on to QPSK', qpsk, await text('#ticks'));
  report(
    'prbs.y keeps its length and goes from 1 to 2 MHz',
    bpsk.prbs.meta.total === 4096 && q.prbs.meta.total === 4096 && bpsk.prbs.rate === 1e6 && q.prbs.rate === 2e6,
    `${bpsk.prbs.meta.total} at ${bpsk.prbs.rate} → ${q.prbs.meta.total} at ${q.prbs.rate}`,
  );
  report(
    'mapper.y stays at 1 MHz and goes from 4,096 to 2,048 samples',
    bpsk.mapper.meta.total === 4096 && q.mapper.meta.total === 2048 && bpsk.mapper.rate === 1e6 && q.mapper.rate === 1e6,
    `${bpsk.mapper.meta.total} at ${bpsk.mapper.rate} → ${q.mapper.meta.total} at ${q.mapper.rate}`,
  );
  report('changed axes reset zoom and markers', !q.mapper.state.zoomed && q.prbs.handle.markers.length === 0);
  await until(async () => (await valueHead()).some((t) => /\[4\]/.test(t)));
  const qpskValue = await valueHead();
  report(
    'an open configuration plot is redrawn from the new root: the constellation goes from 2 to 4 points',
    bpskValue.length === 1 && /\[2\]/.test(bpskValue[0]) && qpskValue.length === 1 && /\[4\]/.test(qpskValue[0]),
    `${bpskValue} → ${qpskValue}`,
  );
  await page.screenshot({ path: `${outDir}/ber-sweep.png` });

  // ------------------------------------------------------------- the end
  const ended = await until(async () => (await page.evaluate(() => window.spike.state().position.state)) === 'ended', 30000);
  report('the sweep ends and the page says so', ended && /ended/.test(await text('#status')), await text('#status'));
  // mapper.x shows prbs.y, which the pop-out watched; nobody watched chan.y.
  await probe('root/mapper', 'x', 'time');
  await probe('root/chan', 'y', 'time');
  const late = await until(async () => (await mainScope('root/mapper', 'x'))?.meta && (await mainScope('root/chan', 'y'))?.meta);
  const alias = await mainScope('root/mapper', 'x');
  const lost = await mainScope('root/chan', 'y');
  report('after the end, an alias of a captured signal returns the frozen samples', late && alias.meta.total === 4096 && !alias.meta.missing, alias.stats);
  report('and a signal nobody watched is reported as not captured', lost?.meta?.missing === 'not captured before sweep ended' && /not captured before sweep ended/.test(lost.stats), lost?.stats);

  // ------------------------------------------------------ a server restart
  await page.evaluate(() => (window.unreloaded = true));
  await pop.evaluate(() => (window.unreloaded = true));
  const old = { attachment: await attachment(), serial: await page.evaluate(() => window.spike.client.serial), pop: await pop.evaluate(() => window.popout.state().serial) };
  await stop();
  await serve();
  const restarted = await until(
    async () =>
      (await attachment()) !== old.attachment &&
      (await pop.evaluate(() => window.popout.state().attachment)) !== old.attachment &&
      (await mainScope('root/mapper', 'y')).meta?.total > 0 &&
      (await popState()).meta?.total > 0,
    15000,
  );
  const now = { serial: await page.evaluate(() => window.spike.client.serial), pop: await pop.evaluate(() => window.popout.state().serial) };
  const unreloaded = (await page.evaluate(() => window.unreloaded)) && (await pop.evaluate(() => window.unreloaded));
  report(
    'after a server restart both windows follow the new attachment at a lower serial, without reloading',
    restarted && unreloaded && now.serial < old.serial && now.pop < old.pop,
    `serial ${old.serial} → ${now.serial}, pop-out ${old.pop} → ${now.pop}`,
  );
  report('the restarted sweep is BPSK again, read-only', /^BPSK 0 dB/.test(await text('#ticks')) && (await hidden('#run')), await text('#ticks'));
  await pop.screenshot({ path: `${outDir}/ber-sweep-popout.png` });

  // ------------------------------------------- a host that fails before attaching
  await stop();
  await serve(['--frame-size', '3'], false);
  const failed = await browser.newPage();
  failed.on('pageerror', (e) => problems.push(`failed-start pageerror: ${e.message}`));
  await failed.goto(`${origin}/`, { waitUntil: 'load' });
  const shownError = await until(async () => /ValueError/.test(await failed.$eval('#error', (e) => e.textContent)), 8000);
  report('a page on a host that failed before attaching anything shows the actual error', shownError, await failed.$eval('#error', (e) => e.textContent));
} catch (error) {
  report('the sweep check ran to the end', false, error instanceof Error ? error.message : String(error));
} finally {
  await browser?.close();
  await stop();
}
report('no page errors', problems.length === 0, problems.join('; '));
console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);
process.exit(results.every(Boolean) ? 0 : 1);
