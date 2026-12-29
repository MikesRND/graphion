// Project one scope of a structure document into what a diagram of it shows.
// A scene holds structure only. Sizes and positions are added by the layout.
import { StructureError, type Bounds, type Dimension, type StructureDocument } from './structure'

/** The path `describe()` gives the block it was called on. */
export const ROOT = 'root'

export interface SceneBlock {
  path: string
  /** The child's registration name, as the script wrote it. */
  name: string
  /** The qualified name of the block's class. */
  definition: string
  /** True when the block has children of its own. */
  composite: boolean
  /** In and Out names, each in declaration order. */
  inputs: string[]
  outputs: string[]
}

export interface SceneEnd {
  /** A block of the scene, or the scope itself for one of its own ports. */
  path: string
  port: string
  /** The selected channel rows as drawn on the wire, such as `[2:4]`, or null for the whole port. */
  range: string | null
}

export interface SceneWire {
  /** Stable for the life of the document: the connection's place in its list. */
  id: string
  source: SceneEnd
  destination: SceneEnd
}

export interface Scene {
  scope: string
  /** The scope's direct children in registration order. */
  blocks: SceneBlock[]
  /** The scope's own In ports. Inside the scope each one supplies a signal. */
  inputs: string[]
  /** The scope's own Out ports. Inside the scope each one receives a signal. */
  outputs: string[]
  /** The connections the scope owns, in recording order. */
  wires: SceneWire[]
}

/** Undo the escaping of `/` and `~` in the last component of a block path. */
export function blockName(path: string): string {
  const component = path.slice(path.lastIndexOf('/') + 1)
  return component.replaceAll('~1', '/').replaceAll('~0', '~')
}

function bound(dimension: Dimension): string {
  if (dimension.kind === 'resolved') return String(dimension.value)
  return 'name' in dimension ? dimension.name : '?'
}

/** Write channel bounds the way a script selects them. */
export function rangeLabel(channels: Bounds): string | null {
  return channels && `[${bound(channels.start)}:${bound(channels.stop)}]`
}

/**
 * Show a scope's children, its own ports and the connections it owns.
 *
 * Nothing is inferred. Every wire is one recorded connection, and a connection that
 * names a block outside the scope is refused instead of being dropped.
 */
export function projectScope(document: StructureDocument, scope: string = ROOT): Scene {
  const records = new Map(document.description.blocks.map((record) => [record.path, record]))
  const find = (path: string) => {
    const record = records.get(path)
    if (!record) throw new StructureError(`The description has no block at ${path}.`)
    return record
  }
  const ports = (path: string, kind: 'In' | 'Out') =>
    find(path)
      .declarations.filter((declaration) => declaration.kind === kind)
      .map((declaration) => declaration.name)

  const root = find(scope)
  const blocks = root.children.map((path): SceneBlock => {
    const record = find(path)
    return {
      path,
      name: blockName(path),
      definition: record.definition.qualname,
      composite: record.children.length > 0,
      inputs: ports(path, 'In'),
      outputs: ports(path, 'Out'),
    }
  })
  const scene: Scene = { scope, blocks, inputs: ports(scope, 'In'), outputs: ports(scope, 'Out'), wires: [] }

  // Seen from inside, the scope's own inputs supply signals and its outputs receive them.
  const supplies = new Map<string, string[]>([[scope, scene.inputs]])
  const receives = new Map<string, string[]>([[scope, scene.outputs]])
  for (const block of blocks) {
    supplies.set(block.path, block.outputs)
    receives.set(block.path, block.inputs)
  }
  document.description.connections.forEach((connection, index) => {
    if (connection.owner !== scope) return
    const { source, destination } = connection
    for (const [end, known] of [[source, supplies] as const, [destination, receives] as const]) {
      if (!known.get(end.path)?.includes(end.port)) {
        throw new StructureError(
          `Connection ${index} of ${scope} uses ${end.path}.${end.port}, which this scope does not show.`,
        )
      }
    }
    scene.wires.push({
      id: `wire-${index}`,
      source: { path: source.path, port: source.port, range: rangeLabel(source.channels) },
      destination: { path: destination.path, port: destination.port, range: rangeLabel(destination.channels) },
    })
  })
  return scene
}
