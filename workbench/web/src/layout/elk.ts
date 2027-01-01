// Automatic layout with ELK Layered: signal flow runs left to right, blocks keep the
// order the script gave them and every wire is routed in horizontal and vertical runs.
import ELK, { type ElkExtendedEdge, type ElkNode } from 'elkjs/lib/elk.bundled.js'
import type { Drawing, DrawnWire, GraphEnd, GraphWire, LayoutEngine, LayoutGraph, Point, SizedNode } from './drawing'
import { BLOCK } from './metrics'

/** One rule set for every model. No option here may name a block or a model. */
const OPTIONS = {
  'elk.algorithm': 'layered',
  'elk.direction': 'RIGHT',
  'elk.edgeRouting': 'ORTHOGONAL',
  // Registration order is the author's reading order. Without it ELK is free to
  // stack parallel branches in any order.
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.layered.spacing.nodeNodeBetweenLayers': '48',
  'elk.spacing.nodeNode': '30',
  'elk.spacing.edgeNode': '20',
  'elk.spacing.edgeEdge': '14',
  'elk.layered.spacing.edgeNodeBetweenLayers': '20',
  'elk.layered.spacing.edgeEdgeBetweenLayers': '14',
  'elk.spacing.edgeLabel': '4',
  // ELK reads the clearance for a child's movable ports from its parent graph.
  'elk.spacing.portsSurrounding': `[top=${BLOCK.header + 2 * BLOCK.inset},left=0,bottom=0,right=0]`,
  'elk.padding': '[top=24,left=24,bottom=24,right=24]',
}

const NODE_OPTIONS = {
  // Ports stay where the sizing rules drew them: declaration order, top to bottom.
  'elk.portConstraints': 'FIXED_POS',
}

// The scope's own ports frame the picture: its inputs enter on the left and its
// outputs leave on the right, whatever they are wired to.
const LAYER = { input: 'FIRST', output: 'LAST' } as const

const portId = ({ node, port }: GraphEnd) => JSON.stringify([node, port])

function route(edge: ElkExtendedEdge): Point[] {
  const [section, ...others] = edge.sections ?? []
  // Each wire belongs to one container and terminates at its boundary. Never truncate a split route.
  if (!section || others.length > 0) throw new Error(`ELK returned no single route for ${edge.id}.`)
  return [section.startPoint, ...(section.bendPoints ?? []), section.endPoint].map(({ x, y }) => ({ x, y }))
}

/** Group only recorded contributions, in connection order, within their own scope. */
function assemblies<T extends GraphWire>(wires: T[]): T[][] {
  const groups = new Map<string, T[]>()
  for (const wire of wires) {
    if (!wire.assembly) continue
    const port = portId(wire.destination)
    const group = groups.get(port)
    if (group) group.push(wire)
    else groups.set(port, [wire])
  }
  return [...groups.values()].filter((group) => group.length > 1)
}

/** ELK can report the junction on any one route. Count both arms of a bend but its route only once. */
function junctionAt({ x, y }: Point, group: DrawnWire[]) {
  let routes = 0
  let left = false, right = false, above = false, below = false
  for (const { points } of group) {
    let through = false
    for (let i = 1; i < points.length; i++) {
      const a = points[i - 1]!
      const b = points[i]!
      if (x < Math.min(a.x, b.x) - 0.5 || x > Math.max(a.x, b.x) + 0.5) continue
      if (y < Math.min(a.y, b.y) - 0.5 || y > Math.max(a.y, b.y) + 0.5) continue
      through = true
      left ||= Math.min(a.x, b.x) < x - 0.5
      right ||= Math.max(a.x, b.x) > x + 0.5
      above ||= Math.min(a.y, b.y) < y - 0.5
      below ||= Math.max(a.y, b.y) > y + 0.5
    }
    if (through) routes++
  }
  return { routes, fourWay: left && right && above && below }
}

// Keep fan-out dots and mark intermediate four-way joins so they cannot read
// as crossings. A T needs no dot. The final join gets only the bar.
function assemblyJoin(group: DrawnWire[]): Point {
  let join: Point | undefined
  for (const wire of group) {
    wire.junctions = wire.junctions.filter((point) => {
      const { routes, fourWay } = junctionAt(point, group)
      if (routes === group.length) {
        join ??= point
        return false
      }
      return routes === 1 || fourWay
    })
  }
  if (!join) throw new Error(`No common join for assembled output ${portId(group[0]!.destination)}.`)
  return join
}

/** Each edge goes in the graph that owns it, including edges to the container's ports. */
function contents(graph: LayoutGraph): Pick<ElkNode, 'children' | 'edges'> {
  // One Brandes–Köpf pass. Prefer the first recorded contribution to each
  // assembled output, independently of any readers outside this scope.
  const first = new Set(assemblies(graph.wires).map((group) => group[0]!))
  return {
    children: graph.nodes.map(buildNode),
    edges: graph.wires.map((wire) => ({
      id: wire.id,
      ...(first.has(wire) && { layoutOptions: { 'elk.layered.priority.straightness': '10' } }),
      sources: [portId(wire.source)],
      targets: [portId(wire.destination)],
      labels: wire.label
        ? [{
            ...wire.label,
            layoutOptions: { 'elk.edgeLabels.placement': 'CENTER', 'elk.edgeLabels.inline': 'true' },
          }]
        : [],
    })),
  }
}

function buildNode(node: SizedNode): ElkNode {
  const inputs = node.ports.filter((port) => port.side === 'in').length
  const ports = node.ports.map((port, i) => ({
    id: portId({ node: node.id, port: port.name }),
    width: 0,
    height: 0,
    ...(node.contents ? {} : { x: port.x, y: port.y }),
    layoutOptions: {
      'elk.port.side': port.side === 'in' ? 'WEST' : 'EAST',
      // ELK numbers ports clockwise, starting at the top. West runs bottom to top.
      'elk.port.index': String(port.side === 'in' ? node.ports.length - 1 - i : i - inputs),
    },
  }))
  const box = { id: node.id, width: node.width, height: node.height, ports }
  if (!node.contents) {
    return {
      ...box,
      layoutOptions: node.kind === 'block'
        ? NODE_OPTIONS
        : { ...NODE_OPTIONS, 'elk.layered.layering.layerConstraint': LAYER[node.kind] },
    }
  }
  const { left, right } = node.contents.padding
  return {
    ...box,
    ...contents(node.contents),
    layoutOptions: {
      ...OPTIONS,
      'elk.portConstraints': 'FIXED_ORDER',
      'elk.padding': `[top=${BLOCK.header + 16},left=${left},bottom=24,right=${right}]`,
      'elk.spacing.portPort': String(BLOCK.row),
      'elk.nodeSize.constraints': '[MINIMUM_SIZE]',
      'elk.nodeSize.minimum': `(${node.width},${node.height})`,
    },
  }
}

/** Flatten the placed hierarchy. Only port positions stay relative to their block. */
function collect(graph: LayoutGraph, parent: ElkNode, drawing: Drawing, x: number, y: number) {
  const placed = new Map(parent.children?.map((node) => [node.id, node]))
  const routed = new Map(parent.edges?.map((edge) => [edge.id, edge]))
  const offset = (point: Point) => ({ x: x + point.x, y: y + point.y })
  for (const { contents, ...node } of graph.nodes) {
    const box = placed.get(node.id)
    if (!box) throw new Error(`ELK returned no box for ${node.id}.`)
    const position = offset({ x: box.x ?? 0, y: box.y ?? 0 })
    if (!contents) {
      drawing.nodes.push({ ...node, ...position })
      continue
    }
    const ports = node.ports.map((port) => {
      const id = portId({ node: node.id, port: port.name })
      const placedPort = box.ports?.find((p) => p.id === id)
      if (placedPort?.x == null || placedPort.y == null) throw new Error(`ELK returned no position for ${id}.`)
      return { ...port, x: placedPort.x, y: placedPort.y }
    })
    drawing.nodes.push({ ...node, ...position, width: box.width!, height: box.height!, expanded: true, ports })
    collect(contents, box, drawing, position.x, position.y)
  }
  const wires = graph.wires.map((wire): DrawnWire => {
    const edge = routed.get(wire.id)
    if (!edge) throw new Error(`ELK returned no route for ${wire.id}.`)
    const label = edge.labels?.[0]
    return {
      ...wire,
      points: route(edge).map(offset),
      junctions: (edge.junctionPoints ?? []).map(offset),
      label: wire.label && { ...wire.label, x: x + (label?.x ?? 0), y: y + (label?.y ?? 0) },
    }
  })
  for (const group of assemblies(wires)) {
    drawing.assemblies.push({ path: graph.scope, port: group[0]!.destination.port, ...assemblyJoin(group) })
  }
  drawing.wires.push(...wires)
}

/** Lay out with ELK on the caller's thread. */
export function elkLayered(): LayoutEngine {
  const elk = new ELK()
  return async (graph) => {
    const input: ElkNode = { id: 'scope', layoutOptions: OPTIONS, ...contents(graph) }
    const output = await elk.layout(input)
    const drawing: Drawing = {
      scope: graph.scope, width: output.width ?? 0, height: output.height ?? 0, nodes: [], wires: [], assemblies: [],
    }
    collect(graph, output, drawing, 0, 0)
    return drawing
  }
}
