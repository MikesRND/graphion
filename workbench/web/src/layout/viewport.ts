// Where a drawing sits in its container. The diagram view asks these questions of a
// remembered pan and zoom, and they need no browser to answer.
import type { Drawing, DrawnWire } from './drawing'

/** A pan and zoom: the container position of the drawing's origin, and its scale. */
export interface Viewport {
  x: number
  y: number
  zoom: number
}

/** A rectangle in drawing units for a target, or in pixels for its container. */
export interface Area {
  x: number
  y: number
  width: number
  height: number
}

/** Whether a viewport puts any part of any node inside an area. */
export function showsNode(drawing: Drawing, viewport: Viewport, area: Area): boolean {
  return drawing.nodes.some((node) => {
    const left = node.x * viewport.zoom + viewport.x
    const top = node.y * viewport.zoom + viewport.y
    return (
      left < area.x + area.width &&
      top < area.y + area.height &&
      left + node.width * viewport.zoom > area.x &&
      top + node.height * viewport.zoom > area.y
    )
  })
}

/**
 * The least pan that brings a whole node into an area, or null while all of it shows.
 *
 * Leave room for the focus ring on both sides where possible. A node that cannot
 * fit keeps its top left corner in view, because its name is there.
 */
export function panToShow(node: Area, viewport: Viewport, area: Area, margin: number): Viewport | null {
  const shift = (start: number, size: number, offset: number, low: number, extent: number) => {
    const from = start * viewport.zoom + offset
    const length = size * viewport.zoom
    if (from >= low && from + length <= low + extent) return 0
    if (length > extent) return low + Math.min(margin, extent / 2) - from
    const inset = Math.min(margin, (extent - length) / 2)
    if (from < low) return low + inset - from
    return low + extent - inset - (from + length)
  }
  const dx = shift(node.x, node.width, viewport.x, area.x, area.width)
  const dy = shift(node.y, node.height, viewport.y, area.y, area.height)
  if (dx === 0 && dy === 0) return null
  return { x: viewport.x + dx, y: viewport.y + dy, zoom: viewport.zoom }
}

/** Show the complete route and its label, or the upstream end if the route cannot fit. */
export function panToWire(wire: DrawnWire, viewport: Viewport, area: Area, margin: number): Viewport | null {
  const xs = wire.points.map((point) => point.x)
  const ys = wire.points.map((point) => point.y)
  if (wire.label) {
    const { x, y, width, height } = wire.label
    xs.push(x, x + width)
    ys.push(y, y + height)
  }
  const x = Math.min(...xs)
  const y = Math.min(...ys)
  const width = Math.max(...xs) - x
  const height = Math.max(...ys) - y
  const tooLarge = width * viewport.zoom > area.width || height * viewport.zoom > area.height
  const target = tooLarge ? { ...wire.points[0]!, width: 0, height: 0 } : { x, y, width, height }
  return panToShow(target, viewport, area, margin)
}
