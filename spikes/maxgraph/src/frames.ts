// What a host says about one probed frame, shared by the diagram page and a popped-out scope.

import { type Signal, stats } from './dsp';
import type { FrameMeta, Freshness, ModelResponse, Observation, Position, Probe } from './types';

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
