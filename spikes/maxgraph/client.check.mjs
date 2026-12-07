// Checks the cursor every page keeps: an attachment and a serial within it. The client is bundled
// to dist/client.js by `npm run build`; fetch is replaced here, so no server is needed:
//
//   node client.check.mjs
//
// The cases are the ones a host that replaces its root, or a restarted server, produces.
import { Client, PendingError, StaleError } from './dist/client.js';

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};

// An observation body as the server writes it: a length-prefixed JSON header and no frames.
function body(attachment, serial, position = { tick: serial }) {
  const header = new TextEncoder().encode(
    JSON.stringify({ attachment, serial, position, frames: {}, arrays: {}, live: null, trace: [], trace_partial: false }),
  );
  const buffer = new ArrayBuffer(4 + header.length);
  new DataView(buffer).setUint32(0, header.length, true);
  new Uint8Array(buffer, 4).set(header);
  return buffer;
}
const doc = (attachment) => ({ schema: 'graphion.inspection.document/1', attachment, model: 'm', capabilities: [] });

// Each request waits until the check answers it, so the check decides the order replies arrive in.
const pending = [];
const sent = [];
globalThis.fetch = (path, init) => {
  sent.push({ path, body: init?.body ? JSON.parse(init.body) : null });
  return new Promise((resolve, reject) => pending.push({ path, resolve, reject }));
};
const answer = (index, reply) => {
  const [{ resolve, reject }] = pending.splice(index, 1);
  if (reply.unreachable) return reject(new TypeError('Failed to fetch'));
  const status = reply.status ?? 200;
  resolve({ status, ok: status < 300, json: async () => reply.json, arrayBuffer: async () => reply.buffer });
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

const attached = [];
let release = null;
const client = new Client(undefined, async (model) => {
  attached.push(model.attachment);
  // The page may take a while to rebind; nothing may be applied meanwhile.
  if (release) await new Promise((resolve) => (release = resolve));
});
const watch = { probes: [{ id: 's', path: 'root/src', port: 'y', channel: 0 }], inspect: null };

// The first document starts a cursor.
let fetched = client.document();
answer(0, { json: doc('A') });
await fetched;
report('the first document binds the page and starts a cursor', attached.join() === 'A' && client.attachment === 'A' && client.serial === 0);

// The cursor goes with every observe: a request for everything first, then since the last serial.
let observed = client.observe(watch);
await settle();
const first = sent.at(-1).body;
answer(0, { buffer: body('A', 5) });
report('a first observe asks for everything, naming the attachment', first.attachment === 'A' && first.since === null && (await observed)?.serial === 5);
observed = client.observe(watch);
await settle();
const second = sent.at(-1).body;
answer(0, { buffer: body('A', 6) });
await observed;
report('a later observe asks since the serial it has, within the attachment', second.attachment === 'A' && second.since === 5 && client.serial === 6);
report('an older serial within the attachment is not applied', client.receive(body('A', 4)) === null && client.serial === 6);

// The host replaced its root: B's serial is lower than A's and must still be taken, once B's document is.
let requests = sent.length;
report('an answer about another attachment is not applied', client.receive(body('B', 1)) === null && client.attachment === 'A' && client.dropped === 1);
await settle();
report('it fetches the current document instead', sent.length === requests + 1 && sent.at(-1).path === '/api/document');
release = true;
answer(0, { json: doc('B') });
await settle();
report('while the page rebinds to B, nothing is applied', attached.join() === 'A,B' && client.receive(body('B', 1)) === null && client.serial === 0);
release();
release = null;
await settle();
report('after it has, a lower serial under B is applied', client.attachment === 'B' && client.receive(body('B', 1))?.serial === 1 && client.serial === 1);

// A's answer, held in flight until now, arrives after B is shown.
requests = sent.length;
report('a late answer about A is discarded', client.receive(body('A', 9)) === null && client.attachment === 'B' && client.serial === 1);
await settle();
answer(0, { json: doc('B') });
await settle();
report('the document it fetches confirms B, and the page is not rebound', sent.length === requests + 1 && attached.join() === 'A,B');

// Two document requests cross; the reply to the older one arrives last and is ignored.
const older = client.document();
const newer = client.document();
await settle();
answer(1, { json: doc('C') });
await settle();
answer(0, { json: doc('D') });
const [olderModel, newerModel] = await Promise.all([older, newer]);
report('a reply to a superseded document request is ignored', olderModel === null && newerModel?.attachment === 'C' && client.attachment === 'C' && attached.join() === 'A,B,C');

// An observation about C that was asked under B's cursor is still about what is shown.
observed = client.observe(watch);
await settle();
report('the cursor after a rebind asks for everything under the new attachment', sent.at(-1).body.attachment === 'C' && sent.at(-1).body.since === null);
answer(0, { buffer: body('C', 2) });
report('and the answer is applied', (await observed)?.serial === 2);

// A change meant for C reaches a server that has attached E: refused, nothing applied, the document fetched.
requests = sent.length;
const acted = client.act('advance', watch, { mode: 'tick' }).then(
  () => null,
  (error) => error,
);
await settle();
report('a change names the attachment it is meant for', sent.at(-1).body.attachment === 'C');
answer(0, { status: 409, json: { error: "the request was about attachment 'C', but 'E' is attached; nothing was done", stale: true, attachment: 'E' } });
const refusal = await acted;
await settle();
report(
  'a refused change says nothing was done and fetches the current document, without asking again',
  refusal instanceof StaleError && /nothing was done/.test(refusal.message) && sent.length === requests + 2 && sent.at(-1).path === '/api/document',
);
answer(0, { json: doc('E') });
await settle();
report('the page then rebinds to E', client.attachment === 'E' && attached.at(-1) === 'E' && sent.filter((r) => r.path === '/api/advance').length === 1);

// A value is drawn only if it is of the attachment shown; the request names it.
let fetchedValue = client.value('root', 'taps');
await settle();
report('a value request names the attachment shown', sent.at(-1).path.includes('attachment=E'));
answer(0, { json: { attachment: 'F', dtype: '<f8', shape: [2], y: [1, 2] } });
const crossed = await fetchedValue.then(() => null, (error) => error);
report('a value tagged with another attachment is not drawn', crossed instanceof StaleError);
await settle();
answer(0, { json: doc('E') });
await settle();
fetchedValue = client.value('root', 'taps');
await settle();
answer(0, { json: { attachment: 'E', dtype: '<f8', shape: [2], y: [1, 2] } });
report('a value of the attachment shown is returned', (await fetchedValue).shape.join() === '2');

// A value the server cannot plot comes back with the reason, which is what the user sees.
fetchedValue = client.value('root', 'big');
await settle();
answer(0, { status: 400, json: { error: 'ValueError: cannot plot 65,537 elements; a plotted value has at most 65,536' } });
const tooBig = await fetchedValue.then(() => null, (error) => error);
report('a value the server cannot plot is refused with its reason', tooBig instanceof Error && /cannot plot 65,537 elements/.test(tooBig.message), tooBig?.message);

// Starting: wait while nothing is attached or the server cannot be reached; give up on a real failure.
const fresh = new Client();
const reasons = [];
let started = fresh.start((reason) => reasons.push(reason));
await settle();
answer(0, { status: 503, json: { error: 'Pending: the host has not attached a model yet', pending: true } });
await new Promise((r) => setTimeout(r, 300));
answer(0, { unreachable: true });
await new Promise((r) => setTimeout(r, 300));
answer(0, { json: doc('G') });
const startedModel = await started;
report('a page waits while the host has attached nothing, or the server is down, and says why', startedModel.attachment === 'G' && reasons.length === 2 && /not attached/.test(reasons[0]) && /cannot be reached/.test(reasons[1]), reasons.join(' | '));
started = new Client().start().then(() => null, (error) => error);
await settle();
answer(0, { status: 400, json: { error: 'Unsupported: the host failed before attaching a model: ValueError: need a positive even bit frame size' } });
const failure = await started;
report('a host that failed before attaching anything is reported as it failed', failure instanceof Error && !(failure instanceof PendingError) && /ValueError: need a positive even/.test(failure.message), failure?.message);

// The tick rate: each client measures it from the positions it accepted, on the server's clock.
const meter = new Client();
const ask = async (attachment, serial, position) => {
  const asked = meter.observe(watch);
  answer(pending.length - 1, { buffer: body(attachment, serial, position) });
  await asked;
  return meter.rate;
};
const running = (tick, time) => ({ state: 'running', tick, time });
const idle = (tick, time) => ({ state: 'idle', tick, time });
fetched = meter.document();
answer(pending.length - 1, { json: doc('R') });
await fetched;
const rates = [
  await ask('R', 1, idle(0, 0)),
  await ask('R', 2, running(0, 120)),
  await ask('R', 3, running(250, 120.25)),
  await ask('R', 4, idle(1000, 121)),
  await ask('R', 5, running(1000, 240)),
  await ask('R', 6, running(1250, 240.25)),
  await ask('R', 7, running(0, 240.5)),
];
report(
  'the tick rate counts only running time, after a long pause too, and starts again after a reset',
  rates.join() === [null, null, 1000, null, null, 1000, null].join(),
  rates.join(),
);

// A request from R is held while the host replaces R with S and S establishes a rate; then R's answer arrives.
const held = meter.observe(watch);
const crossing = meter.observe(watch);
answer(pending.length - 1, { buffer: body('S', 1, running(0, 300)) });
await crossing;
await settle();
answer(pending.length - 1, { json: doc('S') });
await settle();
const established = [await ask('S', 1, running(0, 300)), await ask('S', 2, running(250, 300.25))];
answer(0, { buffer: body('R', 8, running(5000, 250)) });
const late = await held;
await settle();
answer(pending.length - 1, { json: doc('S') });
await settle();
const kept = meter.rate;
const next = await ask('S', 3, running(500, 300.5));
report(
  "a late answer about an earlier attachment leaves the current attachment's rate alone",
  meter.attachment === 'S' && established.join() === ',1000' && late === null && kept === 1000 && next === 1000,
  `${established.join()} → ${kept} → ${next}`,
);

// Within one attachment, an older answer that arrives late is not applied, so it cannot restart the rate.
const behind = meter.observe(watch);
const ahead = await ask('S', 5, running(1000, 301));
answer(0, { buffer: body('S', 4, running(750, 300.75)) });
const stale = await behind;
const after = await ask('S', 6, running(1250, 301.25));
report('a late, older answer within one attachment does not restart the rate', ahead === 1000 && stale === null && after === 1000, `${ahead} → ${after}`);

console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);
process.exit(results.every(Boolean) ? 0 : 1);
