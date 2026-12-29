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

/** Follow recorded children only. A stale link, a leaf or a malformed fragment has no trail. */
export function scopeTrail(structure: StructureDocument, hash: string): string[] | null {
  if (!hash) return [ROOT]
  let path: string
  try {
    path = decodeURIComponent(hash.slice(1))
  } catch {
    return null
  }
  const [first, ...names] = path.split('/')
  if (first !== ROOT) return null
  const blocks = new Map(structure.description.blocks.map((block) => [block.path, block]))
  const trail = [ROOT]
  let parent = ROOT
  for (const name of names) {
    const child = `${parent}/${name}`
    if (!blocks.get(parent)?.children.includes(child) || !blocks.get(child)?.children.length) return null
    trail.push(child)
    parent = child
  }
  return trail
}
