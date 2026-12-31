// Follow only recorded connections. A producer's output has no incoming
// connection, even when one of that block's inputs is wired in a feedback loop.
import { wireConnection, wireId } from './scene'
import { StructureError, type Bounds, type Rows, type StructureDocument } from './structure'
import type { Selection } from './workspace'

interface Port {
  path: string
  port: string
}

/** The rows of this port that belong to a single chain. Null means the whole port. */
export interface TracePort extends Port {
  rows: Rows
}

export interface TraceHop {
  id: string
  owner: string
  source: TracePort
}

/** Start at the queried port or the selected wire's destination and read upstream. */
export interface TraceChain {
  start: TracePort
  hops: TraceHop[]
  terminal: 'Producer' | 'External input'
}

type Interval = [number, number]

function interval(bounds: Bounds, width: number): Interval {
  if (bounds === null) return [0, width]
  if (bounds.start.kind !== 'resolved' || bounds.stop.kind !== 'resolved') {
    throw new StructureError('Cannot trace unresolved channel bounds.')
  }
  return [bounds.start.value, bounds.stop.value]
}

const key = ({ path, port }: Port) => JSON.stringify([path, port])

/** Trace each contributing producer in queried-row order, independently of the current drawing. */
export function trace(structure: StructureDocument, selection: Selection | null): TraceChain[] {
  if (!selection || selection.kind === 'block') return []
  const { blocks, connections } = structure.description
  const records = new Map(blocks.map((block) => [block.path, block]))
  const incoming = new Map<string, number[]>()
  connections.forEach(({ destination }, index) => {
    const name = key(destination)
    const group = incoming.get(name)
    if (group) group.push(index)
    else incoming.set(name, [index])
  })

  const visiting = new Set<string>()
  function walk(at: Port, query: Interval | null, only?: number): TraceChain[] {
    const { path, port } = at
    const id = key(at)
    const declaration = records.get(path)?.declarations.find((d) => d.name === port)
    if (!declaration || (declaration.kind !== 'In' && declaration.kind !== 'Out')) {
      throw new StructureError(`Cannot trace missing port ${path}.${port}.`)
    }
    if (visiting.has(id)) throw new StructureError(`Circular forwarding at ${path}.${port}.`)
    // Whole-port forwarding also works for a scalar with no leading dimension.
    const leading = declaration.shape?.[0]
    if (leading && (leading.kind !== 'resolved' || !Number.isSafeInteger(leading.value))) {
      throw new StructureError(`Cannot determine the row count of ${path}.${port}.`)
    }
    const width = leading?.value ?? 1
    const point = (first: number, last: number): TracePort => ({
      path,
      port,
      rows: first === 0 && last === width ? null : [first, last],
    })
    const [first, last] = query ?? [0, width]
    if (first < 0 || last > width) throw new StructureError(`Trace outside the rows of ${path}.${port}.`)
    const wires = only === undefined ? incoming.get(id) : [only]
    if (!wires) {
      const terminal = declaration.kind === 'In' ? 'External input' : 'Producer'
      return [{ start: point(first, last), hops: [], terminal }]
    }

    visiting.add(id)
    const chains: TraceChain[] = []
    for (const index of wires) {
      const { owner, destination, source } = connections[index]!
      const [placed, end] = interval(destination.channels, width)
      const [taken, stop] = interval(source.channels, end - placed)
      if (end > width || stop - taken !== end - placed) {
        throw new StructureError(`Inconsistent channel ranges on connection ${index}.`)
      }
      const low = Math.max(first, placed)
      const high = Math.min(last, end)
      if (low >= high) continue
      // Coordinates change at both a source selection and a destination placement.
      const offset = taken - placed
      for (const chain of walk(source, [low + offset, high + offset])) {
        // An upstream assembly may have split this interval again. Carry each
        // part back into the current port's coordinates, all the way to the query.
        const rows = chain.start.rows
        const start = rows ? point(rows[0] - offset, rows[1] - offset) : point(low, high)
        const hop = { id: wireId(index), owner, source: chain.start }
        chains.push({ start, hops: [hop, ...chain.hops], terminal: chain.terminal })
      }
    }
    visiting.delete(id)
    return chains.sort((a, b) => (a.start.rows?.[0] ?? 0) - (b.start.rows?.[0] ?? 0))
  }

  if (selection.kind === 'port') return walk(selection, null)
  const index = wireConnection(structure, selection.id)
  if (index === null) return []
  const { destination } = connections[index]!
  return walk(destination, null, index)
}
