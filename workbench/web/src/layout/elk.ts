// Automatic layout with ELK Layered: signal flow runs left to right, blocks keep the
// order the script gave them and every wire is routed in horizontal and vertical runs.
import ELK, { type ElkExtendedEdge, type ElkNode } from 'elkjs/lib/elk.bundled.js'
import type { Drawing, DrawnWire, GraphEnd, LayoutEngine, LayoutGraph, Point } from './drawing'

/** One rule set for every model. No option here may name a block or a model. */
const OPTIONS = {
  'elk.algorithm': 'layered',
  'elk.direction': 'RIGHT',
  'elk.edgeRouting': 'ORTHOGONAL',
  // Registration order is the author's reading order. Without it ELK is free to
  // stack parallel branches in any order.
  'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
  'elk.layered.spacing.nodeNodeBetweenLayers': '72',
  'elk.spacing.nodeNode': '36',
  'elk.spacing.edgeNode': '20',
  'elk.spacing.edgeEdge': '14',
  'elk.layered.spacing.edgeNodeBetweenLayers': '20',
  'elk.layered.spacing.edgeEdgeBetweenLayers': '14',
  'elk.spacing.edgeLabel': '4',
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
  // A flat graph gives each edge one section. Anything else would be drawn wrongly.
  if (!section || others.length > 0) throw new Error(`ELK returned no single route for ${edge.id}.`)
  return [section.startPoint, ...(section.bendPoints ?? []), section.endPoint].map(({ x, y }) => ({ x, y }))
}

/** Lay out with ELK on the caller's thread. */
export function elkLayered(): LayoutEngine {
  const elk = new ELK()
  return async (graph: LayoutGraph): Promise<Drawing> => {
    const input: ElkNode = {
      id: 'scope',
      layoutOptions: OPTIONS,
      children: graph.nodes.map((node) => ({
        id: node.id,
        width: node.width,
        height: node.height,
        layoutOptions:
          node.kind === 'block'
            ? NODE_OPTIONS
            : { ...NODE_OPTIONS, 'elk.layered.layering.layerConstraint': LAYER[node.kind] },
        ports: node.ports.map((port) => ({
          id: portId({ node: node.id, port: port.name }),
          x: port.x,
          y: port.y,
          width: 0,
          height: 0,
          layoutOptions: { 'elk.port.side': port.side === 'in' ? 'WEST' : 'EAST' },
        })),
      })),
      edges: graph.wires.map((wire) => ({
        id: wire.id,
        sources: [portId(wire.source)],
        targets: [portId(wire.destination)],
        // An inline center label gets a stretch of the route to itself, so the reader
        // can tell which wire it belongs to even where wires share a port.
        labels: wire.label
          ? [
              {
                text: wire.label.text,
                width: wire.label.width,
                height: wire.label.height,
                layoutOptions: { 'elk.edgeLabels.placement': 'CENTER', 'elk.edgeLabels.inline': 'true' },
              },
            ]
          : [],
      })),
    }
    const output = await elk.layout(input)
    const placed = new Map((output.children ?? []).map((node) => [node.id, node]))
    const routed = new Map((output.edges ?? []).map((edge) => [edge.id, edge]))
    return {
      scope: graph.scope,
      width: output.width ?? 0,
      height: output.height ?? 0,
      nodes: graph.nodes.map((node) => {
        const { x = 0, y = 0 } = placed.get(node.id) ?? {}
        return { ...node, x, y }
      }),
      wires: graph.wires.map((wire): DrawnWire => {
        const edge = routed.get(wire.id)
        if (!edge) throw new Error(`ELK returned no route for ${wire.id}.`)
        return {
          ...wire,
          points: route(edge),
          junctions: (edge.junctionPoints ?? []).map(({ x, y }) => ({ x, y })),
          label: wire.label && { ...wire.label, x: edge.labels?.[0]?.x ?? 0, y: edge.labels?.[0]?.y ?? 0 },
        }
      }),
    }
  }
}
