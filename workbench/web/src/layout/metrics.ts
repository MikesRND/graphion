// The sizing rules of the generic diagram. The layout reserves room with these numbers
// and the diagram view draws with the same ones, so text fits the boxes it was measured for.
import { rowsText } from '../core/notation'
import type { Scene } from '../core/scene'
import type { Endpoint } from '../core/structure'
import { boundaryId, type GraphNode, type GraphPort, type GraphWire, type LayoutGraph, type SizedNode } from './drawing'

const FAMILY = 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'

/** CSS font shorthands, shared by measurement and drawing. */
export const FONTS = {
  title: `600 13px ${FAMILY}`,
  subtitle: `400 11px ${FAMILY}`,
  port: `400 12px ${FAMILY}`,
  label: `500 11px ${FAMILY}`,
} as const

export const BLOCK = {
  minWidth: 112,
  /** Space between the box edge and its text. */
  padding: 12,
  /** Two 24 px controls flank the title, each with a 4 px gap. */
  control: 28,
  /**
   * Everything above the port rows: 5 units clear, the 24 unit title line with its
   * controls, the 14 unit class line and 6 units clear. The class line starts below
   * the controls, so neither covers any of it.
   */
  header: 49,
  /** The expanded header is inset from the outline. */
  inset: 2,
  /** One row per input and output, paired left and right. */
  row: 22,
  /** Clear space between an input name and the output name on the same row. */
  gutter: 20,
  footer: 8,
} as const

export const BOUNDARY = { height: 28, padding: 14 } as const

export const LABEL = { height: 16, padding: 4 } as const

/** The width of one line of text in a CSS font, in CSS pixels. */
export type TextMeasure = (text: string, font: string) => number

function blockNode(block: Scene['blocks'][number], measure: TextMeasure): SizedNode {
  const widest = (names: string[]) => Math.max(0, ...names.map((name) => measure(name, FONTS.port)))
  const rows = Math.max(block.inputs.length, block.outputs.length)
  const width = Math.ceil(
    Math.max(
      BLOCK.minWidth,
      measure(block.name, FONTS.title) + 2 * BLOCK.padding + (block.composite ? 2 * BLOCK.control : 0),
      measure(block.definition, FONTS.subtitle) + 2 * BLOCK.padding,
      widest(block.inputs) + widest(block.outputs) + BLOCK.gutter + 2 * BLOCK.padding,
    ),
  )
  const port = (side: GraphPort['side']) => (name: string, index: number) => ({
    name,
    side,
    x: side === 'in' ? 0 : width,
    y: BLOCK.header + BLOCK.row * (index + 0.5),
  })
  return {
    id: block.path,
    kind: 'block',
    title: block.name,
    subtitle: block.definition,
    composite: block.composite,
    ...(block.contents && {
      contents: {
        ...sizeScene(block.contents, measure, true),
        padding: { left: Math.ceil(widest(block.inputs)) + 32, right: Math.ceil(widest(block.outputs)) + 32 },
      },
    }),
    width,
    // A compound node spreads its ports evenly below the header. Leave one
    // extra interval for the gaps before the first port and after the last.
    height: block.contents
      ? BLOCK.header + 2 * BLOCK.inset + BLOCK.row * (rows + 1)
      : BLOCK.header + BLOCK.row * rows + BLOCK.footer,
    ports: [...block.inputs.map(port('in')), ...block.outputs.map(port('out'))],
  }
}

// The scope's own input feeds the blocks inside, so its node carries an output-side port.
function boundaryNode(scope: string, kind: 'input' | 'output', name: string, measure: TextMeasure): GraphNode {
  const width = Math.ceil(measure(name, FONTS.title) + 2 * BOUNDARY.padding)
  const side = kind === 'input' ? 'out' : 'in'
  return {
    id: boundaryId(scope, kind, name),
    kind,
    title: name,
    subtitle: '',
    composite: false,
    width,
    height: BOUNDARY.height,
    ports: [{ name, side, x: side === 'in' ? 0 : width, y: BOUNDARY.height / 2 }],
  }
}

/** Give every node and range label of a scene its size. */
export function sizeScene(scene: Scene, measure: TextMeasure, nested = false): LayoutGraph {
  const end = (side: 'input' | 'output', { path, port }: Endpoint) => ({
    node: !nested && path === scene.scope ? boundaryId(scene.scope, side, port) : path,
    port,
  })
  const wires = scene.wires.map((wire): GraphWire => {
    const text = rowsText(wire.source.channels, wire.destination.channels)
    return {
      id: wire.id,
      source: end('input', wire.source),
      destination: end('output', wire.destination),
      label: text
        ? { text, width: Math.ceil(measure(text, FONTS.label)) + 2 * LABEL.padding, height: LABEL.height }
        : null,
    }
  })
  return {
    scope: scene.scope,
    nodes: [
      ...(nested ? [] : scene.inputs.map((name) => boundaryNode(scene.scope, 'input', name, measure))),
      ...scene.blocks.map((block) => blockNode(block, measure)),
      ...(nested ? [] : scene.outputs.map((name) => boundaryNode(scene.scope, 'output', name, measure))),
    ],
    wires,
  }
}
