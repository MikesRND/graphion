// A scope in its own window or tab. The URL names what it shows:
//
//   scope.html?path=root/dut&port=bands&view=spectrum&channel=2
//
// It is a client like the diagram page: its own watch list and its own polls,
// on the execution state every window shares. It never changes that state.
// When the host replaces its model, the window rebinds the same address on its
// own, by the same rules as the diagram page.

import { Client, type Watch } from './client';
import { axesOf, showChannelOptions, type Definition, definitionOf, frameNote, frameText, isStale, observationNotice, probeProblem, signalFor } from './frames';
import { createScope } from './scope';
import type { FrameMeta, ModelResponse, Position, Probe, View } from './types';

const VIEWS: View[] = ['time', 'spectrum', 'constellation', 'array'];
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const params = new URLSearchParams(location.search);
// Replaced, never changed in place, when the user picks another channel: a request already sent keeps what it asked for.
let probe: Probe = { id: 'scope', path: params.get('path') ?? '', port: params.get('port') ?? '', channel: Number(params.get('channel') ?? 0) };
let view = (VIEWS.includes(params.get('view') as View) ? params.get('view') : 'time') as View;
const watch: Watch = { probes: [probe], inspect: null };

let model: ModelResponse | undefined;
let position: Position | null = null;
let meta: FrameMeta | undefined;
// The block the probe was opened on, as the page that opened it saw it; a replaced model must still
// have it at the same path. A hand-written address without one takes the first document's.
let definition: Definition | null = params.get('qualname') ? { module: params.get('module') ?? '', qualname: params.get('qualname')! } : null;
let unavailable: string | null = null;
let asking = false;
const client = new Client(() => void poll(), bind);
const handle = createScope($('host'), { view });

function showStatus() {
  if (!position) return;
  $('observation').textContent = observationNotice(position);
  const where = position.state === 'paused' && position.at ? `paused before ${position.at.path}` : position.state;
  $('status').textContent = [position.label, `tick ${position.tick.toLocaleString('en-US')}`, where].filter(Boolean).join(' · ');
}

// Bind the probe to a document: the first one, or the one a host replaced it with.
function bind(next: ModelResponse) {
  const previous = model;
  model = next;
  position = next.position;
  definition ??= definitionOf(next, probe.path);
  bindProbe(next, previous);
  const kind = next.capabilities.includes('host') ? 'host-driven' : next.capabilities.includes('execution.seek') ? 'recording of' : 'live';
  $('model').textContent = `${kind} ${next.model}`;
  showStatus();
}

function bindProbe(next: ModelResponse, previous?: ModelResponse) {
  meta = undefined;
  unavailable = probeProblem(next, probe, definition);
  // An unavailable probe is not asked for, so it costs the new model nothing.
  watch.probes = unavailable ? [] : [probe];
  if (previous && !unavailable && axesOf(previous, probe) !== axesOf(next, probe)) {
    handle.resetZoom();
    handle.clearMarkers();
  }
  handle.update(null, unavailable ? `unavailable: ${unavailable}` : 'waiting for the first snapshot');
  showChannels();
  $('stats').textContent = '';
  $('host').style.opacity = '1';
  $('error').textContent = unavailable ? `unavailable: ${unavailable}` : '';
}

async function poll() {
  if (asking) return;
  asking = true;
  try {
    const observation = await client.observe(watch);
    if (!observation || !model) return;
    position = observation.position;
    showStatus();
    if (unavailable) return;
    meta = observation.frames[probe.id];
    // A port asked for while the model runs arrives with a later snapshot.
    if (!meta) return;
    const signal = signalFor(observation, probe, model);
    handle.update(signal, signal ? undefined : frameNote(meta));
    $('stats').textContent = frameText(meta, signal, position);
    $('host').style.opacity = isStale(meta, position) ? '0.45' : '1';
    $('error').textContent = '';
  } catch (error) {
    $('error').textContent = error instanceof Error ? error.message : String(error);
  } finally {
    asking = false;
  }
}

// Offer the port's channels in the model now bound; a port with one channel shows no selector.
function showChannels() {
  const decl = model?.description.blocks.find((b) => b.path === probe.path)?.declarations.find((d) => d.name === probe.port);
  showChannelOptions($<HTMLSelectElement>('channel'), decl, probe.channel);
}

function showView() {
  for (const button of document.querySelectorAll<HTMLElement>('[data-view]')) button.classList.toggle('on', button.dataset.view === view);
  document.title = `${probe.port} · ${view}`;
}

$('views').addEventListener('click', (event) => {
  const next = (event.target as HTMLElement).dataset.view as View | undefined;
  if (!next || next === view) return;
  view = next;
  handle.setView(view);
  // The address bar stays a link to exactly what is shown.
  params.set('view', view);
  history.replaceState(null, '', `?${params}`);
  showView();
});

$('channel').addEventListener('change', (event) => {
  if (!model) return;
  // A new id, so an answer already on its way for the old channel is not drawn as the new one.
  const channel = Number((event.target as HTMLSelectElement).value);
  probe = { ...probe, id: `scope.${channel}`, channel };
  bindProbe(model);
  // The address bar stays a link to exactly what is shown.
  params.set('channel', String(probe.channel));
  history.replaceState(null, '', `?${params}`);
  void poll();
});

async function start() {
  $('name').textContent = `${probe.path}.${probe.port}`;
  $('views').innerHTML = VIEWS.map((v) => `<button data-view="${v}">${v}</button>`).join('');
  showView();
  await client.start((reason) => {
    $('status').textContent = `waiting: ${reason}`;
  });
  // Exposed for the spike's own browser checks.
  Object.assign(window, {
    popout: { handle, client, state: () => ({ position, meta, view, unavailable, definition, serial: client.serial, attachment: client.attachment, rate: model?.facts[probe.path]?.ports[probe.port]?.rate?.hz ?? null }) },
  });
  for (;;) {
    // A hidden tab stops asking, so its lease lapses and it costs the model nothing.
    if (!document.hidden) await poll();
    await pause(position?.state === 'running' ? 33 : 150);
  }
}

start().catch((error) => {
  $('error').textContent = error instanceof Error ? error.message : String(error);
});
