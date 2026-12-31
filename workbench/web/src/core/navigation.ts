// A link names one scope in the snapshot. The server never sees the fragment.
import { ROOT } from './scene'
import type { StructureDocument } from './structure'

/** Keep path separators readable. Registration names already escape their own slashes as ~1. */
export function scopeHref(path: string): string {
  return '#' + path.split('/').map(encodeURIComponent).join('/')
}

/**
 * The link that opens a block, or null when it can have none. A name that is not
 * well-formed Unicode cannot be written into an address.
 */
export function scopeLink(path: string): string | null {
  try {
    return scopeHref(path)
  } catch {
    return null
  }
}

/** Decode the requested path. The workspace decides whether it can be opened. */
export function scopePath(hash: string): string | null {
  if (!hash) return ROOT
  try {
    return decodeURIComponent(hash.slice(1))
  } catch {
    return null
  }
}

/** Registration names escape their own slashes, so each separator starts a child. */
export function scopeTrail(path: string): string[] {
  const trail: string[] = []
  for (let i = path.indexOf('/'); i >= 0; i = path.indexOf('/', i + 1)) trail.push(path.slice(0, i))
  trail.push(path)
  return trail
}

/** Follow recorded children only. The root alone can be opened even when it is a leaf. */
export function canOpen(structure: StructureDocument, path: string): boolean {
  return path === ROOT || (scopeLink(path) !== null && isComposite(structure, path))
}

/** Expanding a reachable composite in place needs no address. */
export function isComposite(structure: StructureDocument, path: string): boolean {
  if (!path.startsWith(ROOT + '/')) return false
  const blocks = new Map(structure.description.blocks.map((block) => [block.path, block]))
  let parent = ROOT
  for (const child of scopeTrail(path).slice(1)) {
    if (!blocks.get(parent)?.children.includes(child) || !blocks.get(child)?.children.length) return false
    parent = child
  }
  return true
}
