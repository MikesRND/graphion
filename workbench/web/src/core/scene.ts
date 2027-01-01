// Project one scope of a structure document into what a diagram of it shows.
// A scene holds structure only. Sizes and positions are added by the layout.
import { StructureError, type Endpoint, type StructureDocument } from './structure'

/** The path `describe()` gives the block it was called on. */
export const ROOT = 'root'

export interface SceneBlock {
  path: string
  /** The display name of the child, or the path "root" for a standalone leaf. */
  name: string
  /** The qualified name of the block's class. */
  definition: string
  /** True when the block has children of its own. */
  composite: boolean
  /** Present only while the composite is expanded in this scene. */
  contents?: Scene
  /** In and Out names, each in declaration order. */
  inputs: string[]
  outputs: string[]
}

export interface SceneWire {
  /** Stable for the life of the document: the connection's place in its list. */
  id: string
  source: Readonly<Endpoint>
  destination: Readonly<Endpoint>
  /** True when the connection places a whole output in rows of its owner's assembled output. */
  assembly: boolean
}

export interface Scene {
  scope: string
  /** The scope's direct children in registration order, or the root itself if it is a leaf. */
  blocks: SceneBlock[]
  /** The scope's own In ports. Inside the scope each one supplies a signal. */
  inputs: string[]
  /** The scope's own Out ports. Inside the scope each one receives a signal. */
  outputs: string[]
  /** The connections the scope owns, in recording order. */
  wires: SceneWire[]
}

/** The storage role of an Out that several whole outputs fill, each in its own rows. */
const ASSEMBLED = 'assembled_output'

/** A wire's id. It names the connection by its place in the document, in every scope. */
export const wireId = (connection: number) => `wire-${connection}`

/** The place in the document of the connection a wire id names, or null if the document has none there. */
export function wireConnection(document: StructureDocument, id: unknown): number | null {
  const digits = typeof id === 'string' ? /^wire-(0|[1-9]\d*)$/.exec(id)?.[1] : undefined
  const connection = digits === undefined ? NaN : Number(digits)
  return connection < document.description.connections.length ? connection : null
}

/** Render names on one line. Escape backslashes too, so a literal \n stays distinct from a newline. */
export function displayName(name: string): string {
  return name.replace(/[\\\p{Cc}\u2028\u2029]/gu, (char) => {
    switch (char) {
      case '\\': return '\\\\'
      case '\n': return '\\n'
      case '\r': return '\\r'
      case '\t': return '\\t'
      default: return '\\u' + char.charCodeAt(0).toString(16).padStart(4, '0')
    }
  })
}

/** Undo the escaping of `/` and `~` in the last component of a block path. */
export function blockName(path: string): string {
  const component = path.slice(path.lastIndexOf('/') + 1)
  return displayName(component.replaceAll('~1', '/').replaceAll('~0', '~'))
}

/**
 * Show a scope's children, its own ports and the connections it owns.
 *
 * Nothing is inferred. Every wire is one recorded connection, and a connection that
 * names a block outside the scope is refused instead of being dropped.
 */
export function projectScope(document: StructureDocument, scope: string = ROOT, expanded: readonly string[] = []): Scene {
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

  function project(scope: string): Scene {
    const root = find(scope)
    // A standalone leaf has no interior. Its ports belong on the block itself.
    const standalone = scope === ROOT && root.children.length === 0
    const blocks = (standalone ? [scope] : root.children).map((path): SceneBlock => {
      const record = find(path)
      return {
        path,
        name: blockName(path),
        definition: record.definition.qualname,
        composite: record.children.length > 0,
        ...(record.children.length && expanded.includes(path) ? { contents: project(path) } : {}),
        inputs: ports(path, 'In'),
        outputs: ports(path, 'Out'),
      }
    })
    const scene: Scene = {
      scope,
      blocks,
      inputs: standalone ? [] : ports(scope, 'In'),
      outputs: standalone ? [] : ports(scope, 'Out'),
      wires: [],
    }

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
      // The recorded role and the destination rows say so, whatever produces the signal.
      const assembly =
        destination.path === scope &&
        destination.channels !== null &&
        root.storage?.[destination.port] === ASSEMBLED
      scene.wires.push({ id: wireId(index), source, destination, assembly })
    })
    return scene
  }
  return project(scope)
}
