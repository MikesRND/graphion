// The plain data that crosses from the core to a diagram view: a sized graph going
// into layout and a drawing coming out. Neither holds a structure record or a function.

import { drawnBlock } from '../core/workspace'

export interface Point {
  x: number
  y: number
}

export interface GraphPort {
  name: string
  /** Inputs sit on a node's left edge and outputs on its right edge. */
  side: 'in' | 'out'
  /** The point a wire attaches to, relative to the node's top left corner. */
  x: number
  y: number
}

export interface GraphNode {
  /** A block's path. For one of the scope's own ports, see `boundaryId`. */
  id: string
  kind: 'block' | 'input' | 'output'
  title: string
  subtitle: string
  composite: boolean
  width: number
  height: number
  /** Inputs then outputs, each in declaration order. */
  ports: GraphPort[]
}

export interface GraphEnd {
  node: string
  port: string
}

export interface GraphLabel {
  text: string
  width: number
  height: number
}

export interface GraphWire {
  id: string
  source: GraphEnd
  destination: GraphEnd
  /** True when this wire contributes to an assembled output. */
  assembly: boolean
  /** The channel rows the wire selects or fills, or null when it carries whole ports. */
  label: GraphLabel | null
}

/** A scene with every size decided and no position yet. */
export interface LayoutGraph {
  scope: string
  nodes: SizedNode[]
  wires: GraphWire[]
}

export interface SizedNode extends GraphNode {
  /** The inner graph and clearance for the names of this block's own ports. */
  contents?: LayoutGraph & { padding: { left: number; right: number } }
}

export interface DrawnNode extends GraphNode {
  expanded?: boolean
  x: number
  y: number
}

export interface DrawnLabel extends GraphLabel {
  x: number
  y: number
}

export interface DrawnWire extends GraphWire {
  /** The route from the source port to the destination port, corner by corner. */
  points: Point[]
  /** Dots at fan-out and at intermediate four-way joins of contributions to one output. */
  junctions: Point[]
  /** Centered on a stretch of the route that no other wire shares. */
  label: DrawnLabel | null
}

export interface Drawing {
  scope: string
  width: number
  height: number
  nodes: DrawnNode[]
  wires: DrawnWire[]
  /** One bar at the final join of each visible multi-contributor output. */
  assemblies: (Point & { path: string; port: string })[]
}

/**
 * Place the nodes and route the wires of one graph.
 *
 * The answer is asynchronous so that an engine can later run off the page's thread
 * without changing its callers.
 */
export type LayoutEngine = (graph: LayoutGraph) => Promise<Drawing>

/**
 * Cache drawings for one snapshot. Only the latest request may return a drawing
 * or report an error, even when it goes back to a scope that is already cached.
 */
export function scopeDrawings(
  layout: (scope: string, expanded: readonly string[]) => Promise<Drawing>,
  capacity = 16,
) {
  const drawings = new Map<string, Drawing>()
  let request = 0
  return async (scope: string, expanded: readonly string[] = []): Promise<Drawing | undefined> => {
    const ticket = ++request
    const visible = expanded.filter((path) => drawnBlock(scope, expanded, path)).sort()
    const key = JSON.stringify([scope, visible])
    const cached = drawings.get(key)
    try {
      // Even a cache hit can be superseded in the same turn.
      const drawing = await (cached ?? layout(scope, visible))
      drawings.delete(key)
      drawings.set(key, drawing)
      if (drawings.size > capacity) drawings.delete(drawings.keys().next().value!)
      if (ticket === request) return drawing
    } catch (error) {
      if (ticket === request) throw error
    }
  }
}

/**
 * The node that stands for one of the scope's own ports. A block path starts with
 * `root`, so it never equals this JSON list.
 */
export function boundaryId(scope: string, side: 'input' | 'output', port: string): string {
  return JSON.stringify([scope, side, port])
}
