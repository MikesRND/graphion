// The workspace is what a reader has chosen to look at. The core is its only writer:
// views send intents as plain data, and the reducer answers each with the next state.
import { canOpen, isComposite, scopeTrail } from './navigation'
import { ROOT, wireConnection } from './scene'
import { isRecord, type StructureDocument } from './structure'

/**
 * One item of the model, named as the document names it. A block or a port goes by
 * path and port name. A wire goes by its id, which is its connection's place in the
 * document. The drawing and the inspector share that id for this snapshot only.
 * None of these names depends on what a diagram happens to draw.
 */
export type Selection =
  { kind: 'block'; path: string } | { kind: 'port'; path: string; port: string } | { kind: 'wire'; id: string }

export interface Workspace {
  scope: string
  selection: Selection | null
  /** Expanded paths in this snapshot, including those behind a closed parent. */
  expanded: readonly string[]
}

/** What a view asks for. The reducer decides whether it happens. */
export type Intent =
  | { type: 'select'; item: Selection }
  | { type: 'clear' }
  | { type: 'enter'; path: string }
  | { type: 'up'; path: string }
  | { type: 'expand'; path: string }
  | { type: 'collapse'; path: string }

export const EMPTY_WORKSPACE: Workspace = { scope: ROOT, selection: null, expanded: [] }

/**
 * The item an intent names, rebuilt from its own values. An intent comes from a
 * view, which may later be in another window, so nothing of it is kept or trusted.
 * The answer is null when the document has no such item.
 */
function named(structure: StructureDocument, item: unknown): Selection | null {
  if (!isRecord(item)) return null
  if (item.kind === 'wire') {
    const { id } = item
    return typeof id === 'string' && wireConnection(structure, id) !== null ? { kind: 'wire', id } : null
  }
  const { path, port } = item
  const block = structure.description.blocks.find((record) => record.path === path)
  if (!block || typeof path !== 'string') return null
  if (item.kind === 'block') return { kind: 'block', path }
  if (item.kind !== 'port' || typeof port !== 'string') return null
  const declared = block.declarations.some(
    (declaration) => declaration.name === port && (declaration.kind === 'In' || declaration.kind === 'Out'),
  )
  return declared ? { kind: 'port', path, port } : null
}

/**
 * Answer an intent with the next state. The same state object comes back when
 * nothing changes, so the caller can tell without comparing.
 */
export function reduce(structure: StructureDocument, state: Workspace, intent: Intent): Workspace {
  // Read the type from the value that arrived, not from what its sender promised.
  const request: unknown = intent
  if (!isRecord(request)) return state
  if (request.type === 'expand' || request.type === 'collapse') {
    const { path } = request
    if (typeof path !== 'string' || !drawnBlock(state.scope, state.expanded, path)) return state
    if (!isComposite(structure, path)) return state
    const open = request.type === 'expand'
    if (open === state.expanded.includes(path)) return state
    const expanded = open ? [...state.expanded, path] : state.expanded.filter((item) => item !== path)
    return { ...state, expanded }
  }
  if (request.type === 'enter' || request.type === 'up') {
    const { path } = request
    if (typeof path !== 'string' || path === state.scope) return state
    if (request.type === 'up' && !state.scope.startsWith(path + '/')) return state
    return canOpen(structure, path) ? { ...state, scope: path } : state
  }
  if (request.type === 'clear') return state.selection ? { ...state, selection: null } : state
  if (request.type !== 'select') return state
  const selection = named(structure, request.item)
  if (!selection || sameItem(selection, state.selection)) return state
  return { ...state, selection }
}

/** A descendant is drawn if every composite between it and the scope is open. */
export function drawnBlock(scope: string, expanded: readonly string[], path: string): boolean {
  return path.startsWith(scope + '/') && !closedParent(scope, expanded, path)
}

function closedParent(scope: string, expanded: readonly string[], path: string): string | undefined {
  const trail = scopeTrail(path)
  const index = trail.indexOf(scope)
  if (index < 0) return undefined
  return trail.slice(index + 1, -1).find((parent) => !expanded.includes(parent))
}

/** A wire is inside its owner. A block and its ports are visible even when it is closed. */
export function visibleAncestor(structure: StructureDocument, { scope, selection, expanded }: Workspace): string | null {
  if (!selection) return null
  let path: string
  if (selection.kind === 'wire') {
    const index = wireConnection(structure, selection.id)
    if (index === null) return null
    path = structure.description.connections[index]!.owner
  } else {
    path = selection.path
  }
  if (!path.startsWith(scope + '/')) return null
  return closedParent(scope, expanded, path) ?? (selection.kind === 'wire' && !expanded.includes(path) ? path : null)
}

/** Whether two selections name the same item. */
export function sameItem(a: Selection | null, b: Selection | null): boolean {
  if (!a || !b) return a === b
  if (a.kind === 'wire') return b.kind === 'wire' && a.id === b.id
  if (a.kind !== b.kind || a.path !== b.path) return false
  return a.kind === 'block' || (b.kind === 'port' && a.port === b.port)
}
