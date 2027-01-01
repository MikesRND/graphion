// The structure document as `workbench.structure_document` writes it: Graphion's
// description schema 3, each port's terminal sources and each stream port's rate.

/** The snapshot and the embedded Graphion description can change independently. */
export const WORKBENCH_VERSION = 1
export const SCHEMA_VERSION = 3

export type Dimension =
  | { kind: 'resolved'; value: number }
  | { kind: 'symbol'; name: 'C' | 'N' }
  | { kind: 'axis'; name: string }
  | { kind: 'expression'; operator: 'multiply' | 'divide'; left: Operand; right: Operand }
  | { kind: 'invalid'; type: string }
export type Operand =
  | Extract<Dimension, { kind: 'expression' | 'symbol' }>
  | { kind: 'param'; name: string }
  | { kind: 'fraction'; numerator: number; denominator: number }

export type Dtype =
  { kind: 'resolved'; value: string } | { kind: 'symbol'; name: string } | { kind: 'invalid'; type: string }

export type ValueType =
  { kind: 'array' } | { kind: 'named'; module: string; qualname: string } | { kind: 'opaque'; type: string }

/** A represented Param, Control or default value. The inspector reads these by `kind`. */
export type Value = { kind: string } & Record<string, unknown>

export type DeclarationKind = 'Param' | 'Control' | 'State' | 'In' | 'Out'

export interface Declaration {
  name: string
  kind: DeclarationKind
  value_type: ValueType
  dtype: Dtype | null
  shape: Dimension[] | null
  declared_shape: Dimension[] | null
  default: Value | null
}

export interface ExactRate {
  numerator: number
  denominator: number
}

export interface Context {
  rate: number
  rate_exact: ExactRate | null
  n: number
  channels: number
  dtype: string
  xp: string
}

export interface BlockRecord {
  path: string
  definition: { module: string; qualname: string }
  execution_ownership: string
  phases: Record<string, string[]>
  parameters: Record<string, Value>
  /** Always empty here. A Control's current value is observed, never part of the structure. */
  controls: Record<string, Value>
  declarations: Declaration[]
  children: string[]
  context: Context | null
  storage: Record<string, string> | null
}

/** Half-open channel rows on one end of a connection, or null for the port's full extent. */
export type Bounds = { start: Dimension; stop: Dimension } | null

export interface Endpoint {
  path: string
  port: string
  channels: Bounds
}

export interface Connection {
  owner: string
  source: Endpoint
  destination: Endpoint
}

export interface Unresolved {
  path: string
  declaration: string | null
  fact: string
  reason: string
}

export interface Description {
  schema_version: typeof SCHEMA_VERSION
  profile: string
  topology: 'open' | 'complete'
  blocks: BlockRecord[]
  connections: Connection[]
  unresolved: Unresolved[]
}

/** Half-open channel rows, or null for the full extent. */
export type Rows = [start: number, stop: number] | null

export interface SourceRecord {
  path: string
  port: string
  channels: Rows
  source_channels: Rows
}

export interface RateRecord {
  rate: number
  rate_exact: ExactRate | null
}

/** Facts the exporter derives, labeled with the Graphion function they come from. */
export interface Derived<Fact> {
  origin: string
  /** Indexed by block path, then by port name. */
  ports: Record<string, Record<string, Fact>>
}

export interface StructureDocument {
  workbench_version: typeof WORKBENCH_VERSION
  description: Description
  sources: Derived<SourceRecord[]>
  rates: Derived<RateRecord>
}

/** The document cannot be read as a structure this Workbench understands. */
export class StructureError extends Error {
  override name = 'StructureError'
}

export const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

// Workbench exports after setup, when even symbolic channel ranges have resolved.
function isRow(bound: unknown): bound is { kind: 'resolved'; value: number } {
  return (
    isRecord(bound) &&
    bound.kind === 'resolved' &&
    typeof bound.value === 'number' &&
    Number.isSafeInteger(bound.value) &&
    bound.value >= 0
  )
}

function validChannels(channels: unknown): boolean {
  if (channels === null) return true
  return (
    isRecord(channels) &&
    isRow(channels.start) &&
    isRow(channels.stop) &&
    channels.start.value < channels.stop.value
  )
}

function validContext(context: unknown): boolean {
  if (context === null) return true
  if (!isRecord(context)) return false
  const { rate, rate_exact: exact, n, channels, dtype, xp } = context
  return (
    typeof rate === 'number' &&
    (exact === null ||
      (isRecord(exact) && typeof exact.numerator === 'number' && typeof exact.denominator === 'number')) &&
    typeof n === 'number' &&
    typeof channels === 'number' &&
    typeof dtype === 'string' &&
    typeof xp === 'string'
  )
}

/**
 * Accept parsed JSON as a structure document, or say why it is refused.
 *
 * Check both versions before interpreting any records. Even with an unchanged
 * description, a newer exporter could represent stream rates differently.
 */
export function readStructure(value: unknown): StructureDocument {
  if (!isRecord(value) || !isRecord(value.description)) {
    throw new StructureError('This is not a Workbench structure document: it has no description.')
  }
  if (value.workbench_version !== WORKBENCH_VERSION) {
    const version =
      value.workbench_version === undefined ? 'no version' : `version ${JSON.stringify(value.workbench_version)}`
    throw new StructureError(
      `This Workbench reads structure version ${WORKBENCH_VERSION}, and this document has ${version}. ` +
        'Rebuild the page and export the model from the same checkout.',
    )
  }
  const { description, sources, rates } = value
  if (description.schema_version !== SCHEMA_VERSION) {
    throw new StructureError(
      `This Workbench reads Graphion description schema ${SCHEMA_VERSION}, ` +
        `and this document uses schema ${JSON.stringify(description.schema_version)}.`,
    )
  }
  for (const key of ['blocks', 'connections', 'unresolved']) {
    if (!Array.isArray(description[key])) {
      throw new StructureError(`The description has no list of ${key}.`)
    }
  }
  for (const [name, part] of [['sources', sources] as const, ['rates', rates] as const]) {
    if (!isRecord(part) || typeof part.origin !== 'string' || !isRecord(part.ports)) {
      throw new StructureError(`The document has no ${name} with an origin and ports.`)
    }
  }
  // Check what a diagram and an inspector index into, so a damaged record is refused
  // here with its place instead of failing somewhere inside a projection or a click.
  ;(description.blocks as unknown[]).forEach((block, index) => {
    const whole =
      isRecord(block) &&
      typeof block.path === 'string' &&
      isRecord(block.definition) &&
      typeof block.definition.module === 'string' &&
      typeof block.definition.qualname === 'string' &&
      isRecord(block.parameters) &&
      validContext(block.context) &&
      Array.isArray(block.children) &&
      Array.isArray(block.declarations) &&
      block.declarations.every(
        (declaration) =>
          isRecord(declaration) &&
          typeof declaration.name === 'string' &&
          typeof declaration.kind === 'string' &&
          isRecord(declaration.value_type),
      )
    if (!whole) throw new StructureError(`Block record ${index} of the description is incomplete.`)
  })
  ;(description.unresolved as unknown[]).forEach((record, index) => {
    const whole =
      isRecord(record) &&
      typeof record.path === 'string' &&
      (record.declaration === null || typeof record.declaration === 'string') &&
      typeof record.fact === 'string' &&
      typeof record.reason === 'string'
    if (!whole) throw new StructureError(`Unresolved record ${index} of the description is incomplete.`)
  })
  ;(description.connections as unknown[]).forEach((connection, index) => {
    const incomplete = `Connection record ${index} of the description is incomplete.`
    if (!isRecord(connection) || typeof connection.owner !== 'string') throw new StructureError(incomplete)
    for (const side of ['source', 'destination']) {
      const end = connection[side]
      if (!isRecord(end) || typeof end.path !== 'string' || typeof end.port !== 'string') {
        throw new StructureError(incomplete)
      }
      if (!validChannels(end.channels)) {
        throw new StructureError(
          `Connection record ${index} has invalid ${side} channels. Expected null or a resolved range.`,
        )
      }
    }
  })
  // Cast to StructureDocument: the checks above cover every record the diagram and the
  // inspector index into. The fields inside them are trusted to follow schema 3, which
  // the Python tests pin.
  return value as unknown as StructureDocument
}
