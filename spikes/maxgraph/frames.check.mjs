// Checks the freshness the diagram and the pop-out both derive through src/frames.ts. The module
// must already be bundled to dist/frames.js (`npm run build` does it):
//
//   node frames.check.mjs
//
// The positions and stamps are the ones spikes/inspection/check.py asserts the server sends.
import { frameNote, freshness, shownTick } from './dist/frames.js';

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
};
const meta = (stamp) => ({ dtype: '<f8', shape: [1, 2], channel: 0, total: 2, count: 2, truncated: false, stamp });
const position = (fields) => ({ at: null, error: null, trace: true, total: null, ticks_per_s: null, recording: null, attempt: null, ...fields });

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

console.log(`${results.filter(Boolean).length} of ${results.length} checks passed`);
process.exit(results.every(Boolean) ? 0 : 1);
