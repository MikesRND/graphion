// What a host says about one probed frame, shared by the diagram page and a popped-out scope.

import { type Signal, stats } from './dsp';
import type { BlockRecord, FrameMeta, Freshness, ModelResponse, Observation, Position, Probe, View } from './types';

export type Definition = BlockRecord['definition'];

/** The definition of the block a probe names, to rebind it by when the model is replaced. */
export function definitionOf(model: ModelResponse, path: string): Definition | null {
  return model.description.blocks.find((b) => b.path === path)?.definition ?? null;
}

/**
 * Why a probe cannot be shown in a model, or null when it can: its block must still be there with
 * the same definition, the port must be a signal port, and the channel must exist.
 */
export function probeProblem(model: ModelResponse, probe: Probe, definition: Definition | null): string | null {
  const block = model.description.blocks.find((b) => b.path === probe.path);
  if (!block) return `${probe.path} is not in this model`;
  const same = definition && block.definition.module === definition.module && block.definition.qualname === definition.qualname;
  if (definition && !same) return `${probe.path} is now a ${block.definition.qualname}, not a ${definition.qualname}`;
  const decl = block.declarations.find((d) => d.name === probe.port);
  if (!decl || (decl.kind !== 'In' && decl.kind !== 'Out')) return `${probe.path} has no signal port ${probe.port}`;
  // Only a two-dimensional port has channels; the first dimension counts them.
  const dims = decl.shape ?? [];
  const channels = dims.length === 2 ? dims[0] : null;
  if (channels?.kind === 'resolved' ? probe.channel >= channels.value : dims.length !== 2 && probe.channel !== 0) {
    return `${probe.path}.${probe.port} has no channel ${probe.channel}`;
  }
  return null;
}

/** Plots drawn inside blocks, by block path. */
export type InBlock = Map<string, { port: string; view: View }>;

/**
 * The in-block plots for a document. A block with the same definition at the same path as in the
 * previous document keeps what the user chose for it, a hidden default included; any other block
 * draws its document's display hint.
 */
export function inBlockFor(next: ModelResponse, previous: ModelResponse | undefined, chosen: InBlock): InBlock {
  const plots: InBlock = new Map();
  for (const block of next.description.blocks) {
    const has = (port: string) => block.declarations.some((d) => d.name === port);
    const before = previous ? definitionOf(previous, block.path) : null;
    if (before?.module === block.definition.module && before?.qualname === block.definition.qualname) {
      const hint = chosen.get(block.path);
      if (hint && has(hint.port)) plots.set(block.path, hint);
      continue;
    }
    const hint = next.facts[block.path]?.display;
    if (hint && has(hint.port)) plots.set(block.path, hint);
  }
  return plots;
}

/** What a probe's axes are drawn against; zoom and markers survive a new model only while this is unchanged. */
export function axesOf(model: ModelResponse, probe: Probe): string {
  const decl = model.description.blocks.find((b) => b.path === probe.path)?.declarations.find((d) => d.name === probe.port);
  const rate = model.facts[probe.path]?.ports[probe.port]?.rate?.hz ?? null;
  return JSON.stringify([decl?.dtype ?? null, decl?.shape ?? null, rate]);
}

/** NumPy dtype code to a readable name: '<c16' is complex128. */
export function dtypeName(code: string): string {
  const match = /^[<>|=]?([a-zA-Z])(\d+)$/.exec(code);
  if (!match) return code;
  const names: Record<string, string> = { f: 'float', c: 'complex', i: 'int', u: 'uint', b: 'bool' };
  return `${names[match[1]] ?? match[1]}${Number(match[2]) * 8}`;
}

/**
 * The tick being looked at: the one attempted when the host names it (in progress at a call-step
 * pause, or the one that faulted), else the last completed one.
 */
export function shownTick(position: Position): number {
  return position.attempt ?? position.tick;
}

/** Fresh when the producer ran in the tick being looked at, stale when earlier, unknown without a stamp. */
export function freshness(meta: FrameMeta | undefined, position: Position): Freshness | null {
  if (!meta || meta.missing || meta.stamp === undefined) return null;
  if (meta.stamp === null) return 'unknown';
  return meta.stamp < shownTick(position) ? 'stale' : 'fresh';
}

export function isStale(meta: FrameMeta | undefined, position: Position): boolean {
  return freshness(meta, position) === 'stale';
}

/** The decoded samples of a probe with the port's rate, which only the document knows. */
export function signalFor(observation: Observation, probe: Probe, model: ModelResponse): Signal | null {
  const samples = observation.signals.get(probe.id);
  return samples ? { ...samples, rate: model.facts[probe.path]?.ports[probe.port]?.rate?.hz ?? null } : null;
}

/** Why a probe has nothing to draw. */
export function frameNote(meta: FrameMeta): string {
  return meta.missing ? `no data: ${meta.missing}` : '';
}

/** One line of facts about a frame: type, level, and which tick it is from. */
export function frameText(meta: FrameMeta, signal: Signal | null, position: Position): string {
  if (!signal || meta.missing) return frameNote(meta);
  const s = stats(signal);
  let text = `${dtypeName(meta.dtype!)} [${meta.shape!.join(' × ')}] · peak ${s.peak?.toPrecision(3) ?? '–'} · rms ${s.rms?.toPrecision(3) ?? '–'}`;
  if (s.nonfinite) text += ` · ${s.nonfinite} non-finite`;
  if (meta.truncated) text += ` · first ${meta.count} of ${meta.total} samples`;
  text += meta.stamp == null ? ' · tick unknown' : ` · tick ${meta.stamp} · ${freshness(meta, position)}`;
  return text;
}
