// Shapes of the server payloads. The description follows Graphion's schema v2.

import type { Signal } from './dsp';

export type View = 'time' | 'array' | 'spectrum' | 'constellation';

export type ValueRecord =
  | { kind: 'literal'; value: unknown; dtype?: string }
  | { kind: 'fraction'; numerator: number; denominator: number }
  | { kind: 'summary'; dtype: string; shape: number[] }
  | { kind: 'required' }
  | { kind: 'opaque'; type: string };

export type DimRecord =
  | { kind: 'resolved'; value: number }
  | { kind: 'symbol' | 'axis' | 'param'; name: string }
  | { kind: 'fraction'; numerator: number; denominator: number }
  | { kind: 'expression'; operator: 'multiply' | 'divide'; left: DimRecord; right: DimRecord };

export type DtypeRecord = { kind: 'resolved'; value: string } | { kind: 'symbol'; name: string } | { kind: 'invalid'; type: string };

export interface Declaration {
  name: string;
  kind: 'Param' | 'Control' | 'State' | 'In' | 'Out';
  value_type: { kind: string; module?: string; qualname?: string; type?: string };
  dtype: DtypeRecord | null;
  shape: DimRecord[] | null;
  declared_shape: DimRecord[] | null;
  default: ValueRecord | null;
}

export interface BlockRecord {
  path: string;
  definition: { module: string; qualname: string };
  execution_ownership: string;
  phases: Record<string, string[]>;
  parameters: Record<string, ValueRecord>;
  controls: Record<string, ValueRecord>;
  declarations: Declaration[];
  children: string[];
  context: null | { rate: number; rate_exact: null | { numerator: number; denominator: number }; n: number; channels: number; dtype: string };
  storage: null | Record<string, string>;
}

export interface Connection {
  owner: string;
  source: { path: string; port: string };
  destination: { path: string; port: string };
}

export interface Description {
  schema_version: number;
  profile: string;
  topology: string;
  blocks: BlockRecord[];
  connections: Connection[];
  unresolved: { path: string; declaration: string | null; fact: string; reason: string }[];
}

export interface Facts {
  source: { text: string; uri: string } | null;
  doc: string | null;
  display: { port: string; view: View } | null;
  ports: Record<string, { nbytes: number | null; rate?: { text: string; hz: number } | null; producer?: string | null }>;
}

export interface Position {
  /** Completed ticks, for progress. */
  tick: number;
  /** The tick stamps are compared with when it is not the completed one: in progress at a pause, or faulted. */
  attempt?: number | null;
  state: 'idle' | 'running' | 'paused' | 'faulted' | 'ended';
  at: { path: string; entry: string } | null;
  error: string | null;
  trace: boolean;
  total: number | null;
  index?: number;
  /** What a host calls the root it is running, such as a sweep point. */
  label?: string;
  ticks_per_s: number | null;
  recording: { path: string; ticks: number } | null;
}

export interface ModelResponse {
  schema: string;
  /** Opaque id of the attached root; snapshots carry the same id, and serials are ordered only within one. */
  attachment: string;
  model: string;
  description: Description;
  /** Every port address mapped to the address of the signal it shows, resolved by the core at attachment. */
  endpoints: Record<string, string>;
  facts: Record<string, Facts>;
  origins: Record<string, string>;
  capabilities: string[];
  position: Position;
}

export interface TraceRecord {
  path: string;
  entry: string;
  depth: number;
  order: number;
  t0_us: number;
  // Absent while the call is still open, which happens when a tick is paused part-way,
  // or when it raised and its caller caught the error; `raised` says which.
  us?: number;
  self_us?: number;
  raised?: boolean;
}

/**
 * The tick that last produced a frame's samples, or null when that is not known: an external input,
 * or an output whose producer ran while nobody was observing.
 */
export type Stamp = number | null;

/** How a frame's stamp relates to the tick being shown. */
export type Freshness = 'fresh' | 'stale' | 'unknown';

/**
 * What the server says about one probed channel. `key` names its samples; without it there are none.
 * `missing` is the reason there are none, such as 'unrun', 'unbound' or 'production unverified'.
 */
export interface FrameMeta {
  missing?: string;
  dtype?: string;
  shape?: number[];
  channel?: number;
  /** Samples in the channel, and how many of them were sent. */
  total?: number;
  count?: number;
  truncated?: boolean;
  stamp?: Stamp;
  key?: string;
}

export type LiveValue =
  | { kind: 'scalar'; value: unknown }
  | { kind: 'array'; dtype: string; shape: number[]; head: string; nonfinite: number; peak: number | null; rms: number | null }
  | { kind: 'opaque'; type: string };

export interface LiveBlock {
  controls: Record<string, LiveValue>;
  state: Record<string, LiveValue>;
}

export interface WireHeader {
  attachment: string;
  serial: number;
  position: Position;
  frames: Record<string, FrameMeta>;
  arrays: Record<string, [number, number]>;
  live: LiveBlock | null;
  trace: TraceRecord[];
  trace_partial: boolean;
}

export interface Observation extends WireHeader {
  /** Decoded samples by probe id; the rate is the page's to add, from the document. */
  signals: Map<string, Omit<Signal, 'rate'>>;
  /** Size of the response body, for the page's own cost readout. */
  bytes: number;
}

export interface Probe {
  id: string;
  path: string;
  port: string;
  channel: number;
}
