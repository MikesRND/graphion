// The structural facts of one selected item, read from the document and written out
// as plain rows. An inspector draws them as they are and decides nothing itself.
import { dtypeText, integerText, rangeText, rateText, rowsText, shapeText, typeText, valueText } from './notation'
import { blockName, displayName, wireConnection, wireId } from './scene'
import type { BlockRecord, Declaration, Endpoint, StructureDocument, Unresolved } from './structure'
import type { TraceChain } from './trace'
import type { Selection } from './workspace'

export interface Fact {
  label: string
  value: string
  /** A quieter fact about the same thing, such as its type or its storage role. */
  note?: string
  /** The item this fact names, for a reader who wants to go on to it. */
  select?: Selection
}

export interface FactGroup {
  title: string
  facts: Fact[]
}

export interface Inspection {
  /** The item these facts describe. */
  selection: Selection
  title: string
  subtitle: string
  /** The selected block's own path when it has children and so can be opened. */
  composite: string | null
  /** Present when this composite can be toggled in the diagram. */
  expanded?: boolean
  /** The page supplies the same upstream chains to both views. */
  trace?: TraceChain[]
  /** Only groups that have facts, in reading order. */
  groups: FactGroup[]
}

const portOf = ({ path, port }: Endpoint) => `${displayName(path)}.${port}`

// A port or a Param may be called `constructor` or `toString`. Only a record's own
// entries are the document's, never what every object inherits.
function own<Entry>(record: Record<string, Entry> | null | undefined, name: string): Entry | undefined {
  return record && Object.hasOwn(record, name) ? record[name] : undefined
}

const joined = (...parts: (string | null | undefined | false)[]) => parts.filter(Boolean).join(' · ')

// A port and an array State carry a dtype and a shape. A scalar State has a type alone.
function specText(declaration: Declaration): string {
  if (!declaration.dtype || !declaration.shape) return typeText(declaration.value_type)
  return `${dtypeText(declaration.dtype)} ${shapeText(declaration.shape)}`
}

// Rendering happens after the selection is committed. Reject malformed text
// while the previous item and its facts can still be kept together.
function checkedFact({ note, ...fact }: Fact): Fact {
  if (
    typeof fact.label !== 'string' ||
    typeof fact.value !== 'string' ||
    (note !== undefined && typeof note !== 'string')
  ) {
    throw new Error('Expected text for each inspection fact.')
  }
  return note ? { ...fact, note } : fact
}

function unresolvedGroup(records: Unresolved[]): FactGroup {
  return {
    title: 'Unresolved',
    facts: records.map(({ declaration, fact, reason }) => ({
      label: declaration === null ? fact : `${fact} of ${declaration}`,
      value: reason,
    })),
  }
}

function blockFacts(structure: StructureDocument, block: BlockRecord): Inspection {
  const { path, context, storage, declarations } = block
  const of = (kind: Declaration['kind']) => declarations.filter((declaration) => declaration.kind === kind)
  const role = (name: string) => own(storage, name)
  const ports = (kind: 'In' | 'Out') =>
    of(kind).map((port): Fact => ({
      label: port.name,
      value: specText(port),
      note: joined(role(port.name)),
      select: { kind: 'port', path, port: port.name },
    }))
  const groups: FactGroup[] = [
    {
      title: 'Block',
      facts: [
        { label: 'Path', value: displayName(path) },
        { label: 'Definition', value: `${block.definition.module}.${block.definition.qualname}` },
      ],
    },
    {
      // The names are the fields of Graphion's `Ctx`, which is how a model's author knows them.
      title: 'Context',
      facts: context
        ? [
            { label: 'rate', value: rateText(context.rate, context.rate_exact) },
            { label: 'n', value: integerText(context.n) },
            { label: 'channels', value: integerText(context.channels) },
            { label: 'dtype', value: context.dtype },
            { label: 'xp', value: context.xp },
          ]
        : [],
    },
    {
      title: 'Params',
      facts: of('Param').map((param) => {
        const value = own(block.parameters, param.name)
        return {
          label: param.name,
          value: value ? valueText(value) : 'not recorded',
          note: typeText(param.value_type),
        }
      }),
    },
    {
      // The structure holds no current Control value, so only the declared default can be shown.
      title: 'Controls',
      facts: of('Control').map((control) => {
        const fallback = control.default
        return {
          label: control.name,
          value: !fallback || fallback.kind === 'required' ? 'required' : `default ${valueText(fallback)}`,
          note: typeText(control.value_type),
        }
      }),
    },
    { title: 'Inputs', facts: ports('In') },
    { title: 'Outputs', facts: ports('Out') },
    {
      title: 'State',
      facts: of('State').map((state) => ({
        label: state.name,
        value: specText(state),
        note: joined(role(state.name), state.default && `default ${valueText(state.default)}`),
      })),
    },
    unresolvedGroup(structure.description.unresolved.filter((record) => record.path === path)),
  ]
  return {
    selection: { kind: 'block', path },
    title: blockName(path),
    subtitle: block.definition.qualname,
    composite: block.children.length > 0 ? path : null,
    groups,
  }
}

function portFacts(structure: StructureDocument, block: BlockRecord, port: Declaration): Inspection {
  const { path } = block
  const rate = own(own(structure.rates.ports, path), port.name)
  const role = own(block.storage, port.name)
  const facts: (Fact | null | undefined | false)[] = [
    { label: 'Block', value: displayName(path), select: { kind: 'block', path } },
    { label: 'Direction', value: port.kind === 'In' ? 'Input' : 'Output' },
    port.dtype && { label: 'Dtype', value: dtypeText(port.dtype) },
    port.shape && { label: 'Shape', value: shapeText(port.shape) },
    port.declared_shape && { label: 'Declared shape', value: shapeText(port.declared_shape) },
    rate && { label: 'Rate', value: rateText(rate.rate, rate.rate_exact) },
    role !== undefined && { label: 'Storage', value: role },
  ]
  const here = (end: Endpoint) => end.path === path && end.port === port.name
  const connections = structure.description.connections.flatMap(({ source, destination }, index): Fact[] => {
    const leaves = here(source)
    if (!leaves && !here(destination)) return []
    const rows = rowsText(source.channels, destination.channels)
    return [
      {
        label: leaves ? 'To' : 'From',
        value: portOf(leaves ? destination : source),
        note: rows ?? '',
        select: { kind: 'wire', id: wireId(index) },
      },
    ]
  })
  return {
    selection: { kind: 'port', path, port: port.name },
    title: port.name,
    subtitle: `${port.kind === 'In' ? 'Input' : 'Output'} of ${blockName(path)}`,
    composite: null,
    groups: [
      { title: 'Port', facts: facts.filter((fact) => !!fact) },
      { title: 'Connections', facts: connections },
      unresolvedGroup(
        structure.description.unresolved.filter((record) => record.path === path && record.declaration === port.name),
      ),
    ],
  }
}

function wireFacts(structure: StructureDocument, id: string, connection: number): Inspection {
  const { owner, source, destination } = structure.description.connections[connection]!
  const end = (label: string, { path, port, channels }: Endpoint): Fact[] => [
    { label, value: portOf({ path, port, channels }), select: { kind: 'port', path, port } },
    { label: `${label} channels`, value: rangeText(channels) ?? 'all' },
  ]
  const name = ({ path, port }: Endpoint) => `${blockName(path)}.${port}`
  return {
    selection: { kind: 'wire', id },
    title: `${name(source)} → ${name(destination)}`,
    subtitle: 'Connection',
    composite: null,
    groups: [
      {
        title: 'Connection',
        facts: [
          { label: 'Owner', value: displayName(owner), select: { kind: 'block', path: owner } },
          ...end('Source', source),
          ...end('Destination', destination),
        ],
      },
      // Bounds that stayed symbolic are reported once, on the block that owns the connections.
      unresolvedGroup(
        structure.description.unresolved.filter((record) => record.path === owner && record.fact === 'channels'),
      ),
    ],
  }
}

/**
 * The facts of a selected block, port or wire, or null when the document has no
 * such item. Every value is a record of the document, written out and never inferred.
 */
export function inspect(structure: StructureDocument, selection: Selection): Inspection | null {
  let inspection: Inspection
  if (selection.kind === 'wire') {
    const connection = wireConnection(structure, selection.id)
    if (connection === null) return null
    inspection = wireFacts(structure, selection.id, connection)
  } else {
    const block = structure.description.blocks.find((record) => record.path === selection.path)
    if (!block) return null
    if (selection.kind === 'block') inspection = blockFacts(structure, block)
    else {
      const port = block.declarations.find(
        (declaration) =>
          declaration.name === selection.port && (declaration.kind === 'In' || declaration.kind === 'Out'),
      )
      if (!port) return null
      inspection = portFacts(structure, block, port)
    }
  }
  const groups = inspection.groups
    .filter((group) => group.facts.length > 0)
    .map(({ title, facts }) => ({ title, facts: facts.map(checkedFact) }))
  return { ...inspection, groups }
}
