// The plain data that crosses from the core to a diagram view: a sized graph going
// into layout and a drawing coming out. Neither holds a structure record or a function.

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
  /** The channel rows the wire selects or fills, or null when it carries whole ports. */
  label: GraphLabel | null
}

/** A scene with every size decided and no position yet. */
export interface LayoutGraph {
  scope: string
  nodes: GraphNode[]
  wires: GraphWire[]
}

export interface DrawnNode extends GraphNode {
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
  /** Where this wire leaves a trunk it shares with another wire from the same port. */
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
export function scopeDrawings(layout: (scope: string) => Promise<Drawing>) {
  const drawings = new Map<string, Drawing>()
  let request = 0
  return async (scope: string): Promise<Drawing | undefined> => {
    const ticket = ++request
    const cached = drawings.get(scope)
    if (cached) return cached

    try {
      const drawing = await layout(scope)
      drawings.set(scope, drawing)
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
