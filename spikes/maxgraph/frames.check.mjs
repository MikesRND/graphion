// Checks the freshness the diagram and the pop-out both derive through src/frames.ts. The module
// must already be bundled to dist/frames.js (`npm run build` does it):
//
//   node frames.check.mjs
//
// The positions and stamps are the ones spikes/inspection/check.py asserts the server sends.
import { axesOf, boundsCount, boundsText, channelsOf, definitionOf, frameNote, freshness, inBlockFor, probeProblem, rangeText, shownTick } from './dist/frames.js';

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const meta = (stamp) => ({ dtype: '<f8', shape: [1, 2], channel: 0, total: 2, count: 2, truncated: false, stamp });
const position = (fields) => ({ at: null, error: null, trace: true, total: null, recording: null, attempt: null, ...fields });

// A sibling fault in tick 2: one tick completed, tick 2 attempted.
const faulted = position({ tick: 1, attempt: 2, state: 'faulted' });
const labels = [meta(2), meta(null), meta(1)].map((m) => freshness(m, faulted));
report('after a fault, A is fresh, B unknown and C stale against the attempted tick', labels.join() === 'fresh,unknown,stale', labels.join());

// A call-step pause inside tick 2: a finished child is fresh, an untouched one stale, an open one unknown.
const paused = position({ tick: 1, attempt: 2, state: 'paused' });
const pausedLabels = [meta(2), meta(1), meta(null)].map((m) => freshness(m, paused));
report('at a pause, freshness compares with the tick in progress', shownTick(paused) === 2 && pausedLabels.join() === 'fresh,stale,unknown', pausedLabels.join());

// Between ticks there is no attempt; the completed tick is the one shown.
const idle = position({ tick: 3, state: 'idle' });
report('between ticks the completed tick is shown', shownTick(idle) === 3 && freshness(meta(3), idle) === 'fresh' && freshness(meta(2), idle) === 'stale');

// A replay position carries no attempt either.
const replay = position({ tick: 5, state: 'idle', total: 6, index: 2 });
report('a replayed frame is fresh when its recorded stamp is the recorded tick', freshness(meta(5), replay) === 'fresh');

for (const reason of ['unrun', 'unbound', 'production unverified']) {
  const missing = { missing: reason };
  report(`a frame missing as ${reason} has no freshness and says why`, freshness(missing, idle) === null && frameNote(missing) === `no data: ${reason}`);
}

// Rebinding a probe when a host replaces its model: same block definition, a signal port, a valid channel.
const resolved = (value) => ({ kind: 'resolved', value });
const doc = (qualname, shape, hz) => ({
  description: {
    blocks: [
      {
        path: 'root/src',
        definition: { module: 'm', qualname },
        declarations: [
          { name: 'y', kind: 'Out', dtype: resolved('<f8'), shape },
          { name: 'gain', kind: 'Param', dtype: null, shape: null },
        ],
      },
    ],
  },
  facts: { 'root/src': { ports: { y: { rate: { text: '', hz } } } } },
});
const before = doc('Tone', [resolved(2), resolved(64)], 1e6);
const probe = (port, channel = 0, path = 'root/src') => ({ id: 'p', path, port, channel });
const defn = definitionOf(before, 'root/src');
report('a probe on the same definition, port and channel rebinds', probeProblem(doc('Tone', [resolved(2), resolved(32)], 2e6), probe('y', 1), defn) === null);
const problems = [
  [doc('Tone', [resolved(2), resolved(64)], 1e6), probe('y', 0, 'root/gone'), /not in this model/],
  [doc('Noise', [resolved(2), resolved(64)], 1e6), probe('y'), /now a Noise, not a Tone/],
  ...[-1, 0.5, Infinity, NaN].map((channel) => [before, probe('y', channel), /invalid channel/]),
  [before, probe('gain'), /no signal port gain/],
  [before, probe('z'), /no signal port z/],
  [doc('Tone', [resolved(1), resolved(64)], 1e6), probe('y', 1), /no channel 1/],
  [doc('Tone', [resolved(64)], 1e6), probe('y', 1), /no channel 1/],
];
const reasons = problems.map(([model, p]) => probeProblem(model, p, defn));
report('a gone block, another definition, a non-signal or missing port and a lost channel are unavailable', reasons.every((r, i) => problems[i][2].test(r ?? '')), reasons.join(' | '));
// Channels: a port with two axes or more counts them on its leading axis; any other is shown whole.
const cube = doc('Tone', [resolved(3), resolved(4), resolved(8)], 1e6);
const counts = [[resolved(6), resolved(256)], [resolved(3), resolved(4), resolved(8)], [resolved(64)], [], [{ kind: 'symbol', name: 'C' }, resolved(8)]].map((shape) => channelsOf({ shape }));
report(
  'a port offers its leading axis as channels only when it has a second axis',
  counts.join() === '6,3,1,1,1' && probeProblem(cube, probe('y', 2), defn) === null && /no channel 3/.test(probeProblem(cube, probe('y', 3), defn) ?? ''),
  counts.join(),
);
const bounds = (start, stop) => ({ start: resolved(start), stop: resolved(stop) });
const symbolic = { start: { kind: 'symbol', name: 'C' }, stop: { kind: 'expression', operator: 'multiply', left: { kind: 'fraction', numerator: 2, denominator: 1 }, right: { kind: 'symbol', name: 'C' } } };
const named = [boundsText(null), boundsText(bounds(2, 4)), boundsText(bounds(4, 5)), boundsText(bounds(4, 6), 'ch', 'ch'), boundsText(symbolic), rangeText(0, 2)];
report(
  'a channel range is named by its first and last channel, or by its declared bounds while unresolved',
  named.join('|') === '|channels 2–3|channel 4|ch 4–5|channels C:2·C|channels 0–1' && boundsCount(bounds(2, 4)) === 2 && boundsCount(symbolic) === null && boundsCount(null) === null,
  named.join(' | '),
);
const axes = axesOf(before, probe('y'));
report(
  'axes change with shape or rate, not with nothing',
  axes === axesOf(doc('Tone', [resolved(2), resolved(64)], 1e6), probe('y')) &&
    axes !== axesOf(doc('Tone', [resolved(2), resolved(32)], 1e6), probe('y')) &&
    axes !== axesOf(doc('Tone', [resolved(2), resolved(64)], 2e6), probe('y')),
);

// In-block plots across a replaced model: the user's choices stay with the same block, defaults elsewhere.
const plotted = (blocks) => ({
  description: { blocks: blocks.map(([path, qualname]) => ({ path, definition: { module: 'm', qualname }, declarations: [{ name: 'y', kind: 'Out' }] })) },
  facts: Object.fromEntries(blocks.map(([path]) => [path, { display: { port: 'y', view: 'time' }, ports: {} }])),
});
const old = plotted([['root/scope', 'Scope'], ['root/meter', 'Meter'], ['root/swap', 'Tone']]);
// The user hid root/scope's default and kept the others; root/swap is now another block; root/new is new.
const chosen = new Map([['root/meter', { port: 'y', view: 'spectrum' }], ['root/swap', { port: 'y', view: 'spectrum' }]]);
const plots = inBlockFor(plotted([['root/scope', 'Scope'], ['root/meter', 'Meter'], ['root/swap', 'Noise'], ['root/new', 'Scope']]), old, chosen);
report(
  'a hidden default stays hidden and a chosen plot stays, on the same blocks; other blocks draw their defaults',
  !plots.has('root/scope') && plots.get('root/meter')?.view === 'spectrum' && plots.get('root/swap')?.view === 'time' && plots.get('root/new')?.view === 'time',
  JSON.stringify([...plots]),
);

console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);
process.exit(results.every(Boolean) ? 0 : 1);
