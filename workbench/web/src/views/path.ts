import type { Point } from '../layout/drawing'

/** An SVG path through the corners of a route, with each corner rounded where the runs allow. */
export function wirePath(points: Point[], radius = 5): string {
  const [first, ...rest] = points
  if (!first) return ''
  let path = `M${first.x} ${first.y}`
  rest.forEach((corner, index) => {
    const before = points[index]!
    const after = rest[index + 1]
    if (!after) {
      path += `L${corner.x} ${corner.y}`
      return
    }
    // A corner takes at most half of each run, so two corners never overlap.
    const cut = (toward: Point) => {
      const length = Math.hypot(toward.x - corner.x, toward.y - corner.y)
      const r = Math.min(radius, length / 2)
      return length === 0
        ? corner
        : { x: corner.x + ((toward.x - corner.x) * r) / length, y: corner.y + ((toward.y - corner.y) * r) / length }
    }
    const enter = cut(before)
    const leave = cut(after)
    path += `L${enter.x} ${enter.y}Q${corner.x} ${corner.y} ${leave.x} ${leave.y}`
  })
  return path
}
