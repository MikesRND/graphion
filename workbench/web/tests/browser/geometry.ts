// What Chrome drew, read back in CSS pixels, and the rules every scene must meet.
// The rules name no model: each one is stated against the exported document.
import { expect, type Frame, type Page } from '@playwright/test'
import { boundaryId } from '../../src/layout/drawing'
import { BLOCK } from '../../src/layout/metrics'
import { block, portNames, type RawStructure } from '../fixtures'

export interface Box {
  x: number
  y: number
  width: number
  height: number
}
export interface Point {
  x: number
  y: number
}
export interface Drawn {
  viewport: { width: number; height: number }
  /** The diagram's own element. Beside an inspector it is narrower than the window. */
  area: Box
  /** Screen pixels per layout unit. */
  zoom: number
  controls: Box
  bars: Box[]
  nodes: (Box & { id: string; kind: string; expanded: boolean })[]
  ports: (Point & { node: string; port: string })[]
  wires: {
    id: string
    source: [string, string]
    destination: [string, string]
    samples: Point[]
    junctions: Box[]
  }[]
  /** Each range label's pill, with the extent of the text inside it. */
  labels: (Box & { wire: string; text: string; ink: Box })[]
  /** The extent of each name as drawn: one line of text, without its element's padding. */
  texts: (Box & { node: string; role: 'title' | 'subtitle' | 'port'; text: string })[]
  /** The expand and enter controls, by their 24 px targets. */
  buttons: (Box & { node: string; role: 'disclosure' | 'open' })[]
}

/** One scope of a document and the composites expanded in it. */
export interface Scene {
  scope: string
  expanded: readonly string[]
}

export const ROOT_SCENE: Scene = { scope: 'root', expanded: [] }

/** Read the drawn geometry from the frame's own document, in CSS pixels of the frame. */
export function read(frame: Frame): Promise<Drawn> {
  return frame.evaluate(() => {
    const box = (element: Element | Range) => {
      const { x, y, width, height } = element.getBoundingClientRect()
      return { x, y, width, height }
    }
    const owner = (element: Element) => element.closest<HTMLElement>('[data-node]')!.dataset.node!
    const ink = (element: Element) => {
      const range = document.createRange()
      range.selectNodeContents(element)
      return box(range)
    }
    const texts = (selector: string, role: 'title' | 'subtitle' | 'port') =>
      [...document.querySelectorAll<HTMLElement>(selector)]
        .map((element) => ({ node: owner(element), role, text: element.textContent ?? '', ...ink(element) }))
        .filter(({ text }) => text !== '')
    const buttons = (selector: string, role: 'disclosure' | 'open') =>
      [...document.querySelectorAll<HTMLElement>(selector)].map((element) => ({
        node: owner(element),
        role,
        ...box(element),
      }))
    const view = document.querySelector<HTMLElement>('.react-flow__viewport')!
    return {
      viewport: { width: innerWidth, height: innerHeight },
      area: box(document.querySelector('.wb-diagram')!),
      zoom: new DOMMatrixReadOnly(getComputedStyle(view).transform).a,
      bars: [...document.querySelectorAll('.wb-assembly')].map(box),
      controls: box(document.querySelector('.react-flow__controls')!),
      nodes: [...document.querySelectorAll<HTMLElement>('[data-node]')].map((element) => ({
        id: element.dataset.node!,
        kind: element.dataset.kind!,
        expanded: element.dataset.expanded === 'true',
        ...box(element),
      })),
      ports: [...document.querySelectorAll<HTMLElement>('[data-port]')].map((element) => {
        const { x, y, width, height } = box(element)
        return { node: owner(element), port: element.dataset.port!, x: x + width / 2, y: y + height / 2 }
      }),
      wires: [...document.querySelectorAll<SVGPathElement>('path[data-wire]')].map((path) => {
        const toScreen = path.getScreenCTM()!
        const length = path.getTotalLength()
        const samples = []
        for (let along = 0; along < length; along += 1) samples.push(path.getPointAtLength(along))
        samples.push(path.getPointAtLength(length))
        const { wire, sourceNode, sourcePort, destinationNode, destinationPort } = path.dataset
        return {
          id: wire!,
          source: [sourceNode!, sourcePort!] as [string, string],
          destination: [destinationNode!, destinationPort!] as [string, string],
          samples: samples.map((point) => {
            const { x, y } = point.matrixTransform(toScreen)
            return { x, y }
          }),
          junctions: [...path.parentElement!.querySelectorAll('circle')].map(box),
        }
      }),
      labels: [...document.querySelectorAll<SVGGElement>('[data-label]')].map((group) => ({
        wire: group.dataset.label!,
        text: group.textContent ?? '',
        ...box(group.querySelector('rect')!),
        ink: box(group.querySelector('text')!),
      })),
      texts: [
        ...texts('.wb-title', 'title'),
        ...texts('.wb-subtitle', 'subtitle'),
        ...texts('.wb-port-name', 'port'),
      ],
      buttons: [...buttons('.wb-disclosure', 'disclosure'), ...buttons('.wb-open', 'open')],
    }
  })
}

export const within = (point: Point, area: Box, margin = 0) =>
  point.x > area.x + margin &&
  point.x < area.x + area.width - margin &&
  point.y > area.y + margin &&
  point.y < area.y + area.height - margin

const overlap = (a: Box, b: Box, gap = 0) =>
  a.x < b.x + b.width + gap && b.x < a.x + a.width + gap && a.y < b.y + b.height + gap && b.y < a.y + a.height + gap

/** Whether all of `inner` lies in `outer`, give or take a rounding of the fitted scale. */
const contains = (outer: Box, inner: Box, slack = 0.5) =>
  inner.x >= outer.x - slack &&
  inner.y >= outer.y - slack &&
  inner.x + inner.width <= outer.x + outer.width + slack &&
  inner.y + inner.height <= outer.y + outer.height + slack

const shrink = ({ x, y, width, height }: Box, by: number): Box => ({
  x: x + by,
  y: y + by,
  width: width - 2 * by,
  height: height - 2 * by,
})

const isAncestor = (ancestor: string, path: string) => path.startsWith(`${ancestor}/`)

/** The least clear space between two names, in layout units. */
const CLEAR = 3

/**
 * A connection's rows as its label must read, restated here from the raw record so
 * that the check does not borrow the page's own notation.
 */
function rangeLabel(source: unknown, destination: unknown): string | null {
  const rows = (channels: unknown) => {
    if (channels === null) return null
    const { start, stop } = channels as { start: { value: number }; stop: { value: number } }
    return `[${start.value}:${stop.value}]`
  }
  const placed = rows(destination)
  const selected = rows(source)
  return placed ? [selected, '→', placed].filter(Boolean).join(' ') : selected
}

export function expectVisible({ area, controls, nodes, labels, texts, wires, bars }: Drawn) {
  const inView = ({ x, y }: Point) =>
    x >= area.x && y >= area.y && x <= area.x + area.width && y <= area.y + area.height
  expect(nodes.length).toBeGreaterThan(0)
  for (const box of [...nodes, ...labels, ...texts, ...bars]) {
    const right = box.x + box.width
    const bottom = box.y + box.height
    expect(inView(box) && inView({ x: right, y: bottom }), JSON.stringify(box)).toBe(true)
    const clear =
      right <= controls.x ||
      box.x >= controls.x + controls.width ||
      bottom <= controls.y ||
      box.y >= controls.y + controls.height
    expect(clear, `controls cover ${JSON.stringify(box)}`).toBe(true)
  }
  for (const wire of wires) {
    expect(wire.samples.find((point) => !inView(point) || within(point, controls)), wire.id).toBeUndefined()
  }
}

/** The blocks a scene shows: the scope's children, and those of every expanded composite among them. */
export function shownBlocks(structure: RawStructure, { scope, expanded }: Scene): string[] {
  const children = block(structure, scope).children
  // A standalone leaf has no interior and is drawn as itself.
  if (children.length === 0) return [scope]
  const visit = (path: string): string[] =>
    block(structure, path).children.flatMap((child) => [child, ...(expanded.includes(child) ? visit(child) : [])])
  return visit(scope)
}

/** The connections a scene shows, each with its place in the document, which its wire id carries. */
export function shownConnections(structure: RawStructure, scene: Scene) {
  const open = shownBlocks(structure, scene).filter((path) => scene.expanded.includes(path))
  const owners = new Set([scene.scope, ...open])
  return structure.description.connections
    .map((connection, index) => ({ ...connection, id: `wire-${index}` }))
    .filter((connection) => owners.has(connection.owner))
}

/**
 * Wait until the view has drawn the scene, fitted it into its container and come to rest.
 * A drawing can be wholly visible before its fit has centered it, so two readings a
 * frame apart must agree.
 */
export async function settled(page: Page, structure: RawStructure, scene: Scene = ROOT_SCENE): Promise<Drawn> {
  const frame = page.frames().at(-1)!
  let drawn!: Drawn
  await expect(async () => {
    const earlier = await read(frame)
    await frame.evaluate(() => new Promise((next) => requestAnimationFrame(() => requestAnimationFrame(next))))
    drawn = await read(frame)
    expect(drawn.wires).toHaveLength(shownConnections(structure, scene).length)
    expectVisible(drawn)
    expect(drawn.nodes).toEqual(earlier.nodes)
  }).toPass({ timeout: 10_000 })
  return drawn
}

/** Rounded bends pass close to the original junction. Sample the actual SVG paths. */
export function wiresAt(drawn: Drawn, mark: Box) {
  const x = mark.x + mark.width / 2
  const y = mark.y + mark.height / 2
  return drawn.wires.filter((wire) => wire.samples.some((p) => Math.hypot(p.x - x, p.y - y) < 3 * drawn.zoom))
}

/**
 * The pass criteria of a diagram: every block and wire of the scene and nothing else,
 * ports in declaration order, wires on their named ports and clear of unrelated blocks,
 * and no block over another.
 */
export function expectDrawn(drawn: Drawn, structure: RawStructure, scene: Scene = ROOT_SCENE) {
  const { scope } = scene
  const standalone = block(structure, scope).children.length === 0
  const boundary = (side: 'input' | 'output') =>
    standalone
      ? []
      : portNames(structure, scope, side === 'input' ? 'In' : 'Out').map((name) => boundaryId(scope, side, name))
  const blocks = shownBlocks(structure, scene)
  expect(drawn.nodes.map((node) => node.id).sort()).toEqual(
    [...boundary('input'), ...blocks, ...boundary('output')].sort(),
  )
  expect(drawn.nodes.filter((node) => node.expanded).map((node) => node.id).sort()).toEqual(
    blocks.filter((path) => scene.expanded.includes(path)).sort(),
  )

  // Ports are drawn on the node's edges, top to bottom in declaration order. One of
  // the scope's own ports faces inward: its input supplies a signal from the left.
  for (const node of drawn.nodes) {
    const ports = drawn.ports.filter((port) => port.node === node.id).sort((a, b) => a.y - b.y)
    const left = ports.filter((port) => Math.abs(port.x - node.x) < 1).map((port) => port.port)
    const right = ports.filter((port) => Math.abs(port.x - (node.x + node.width)) < 1).map((port) => port.port)
    expect(left.length + right.length, `every port of ${node.id} is on an edge`).toBe(ports.length)
    if (node.kind === 'block') {
      expect(left).toEqual(portNames(structure, node.id, 'In'))
      expect(right).toEqual(portNames(structure, node.id, 'Out'))
    } else {
      const [, , name] = JSON.parse(node.id) as [string, string, string]
      expect(node.kind === 'input' ? [left, right] : [right, left]).toEqual([[], [name]])
    }
  }

  // Every recorded connection of the scene is one wire, and nothing else is.
  const connections = shownConnections(structure, scene)
  const end = (side: 'input' | 'output', { path, port }: { path: string; port: string }): [string, string] => [
    path === scope ? boundaryId(scope, side, port) : path,
    port,
  ]
  const byId = (a: { id: string }, b: { id: string }) => a.id.localeCompare(b.id)
  expect(drawn.wires.map(({ id, source, destination }) => ({ id, source, destination })).sort(byId)).toEqual(
    connections
      .map(({ id, source, destination }) => ({
        id,
        source: end('input', source),
        destination: end('output', destination),
      }))
      .sort(byId),
  )

  const owners = new Map(connections.map((connection) => [connection.id, connection.owner]))
  for (const wire of drawn.wires) {
    const port = ([node, name]: [string, string]) =>
      drawn.ports.find((candidate) => candidate.node === node && candidate.port === name)!
    const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
    expect(distance(wire.samples[0]!, port(wire.source)), `${wire.id} starts on its source port`).toBeLessThan(1)
    expect(
      distance(wire.samples.at(-1)!, port(wire.destination)),
      `${wire.id} ends on its destination port`,
    ).toBeLessThan(1)
    // A wire runs inside the composite that owns it and so inside that composite's
    // ancestors. Any other block is unrelated to it.
    const owner = owners.get(wire.id)!
    for (const node of drawn.nodes) {
      if (node.id === owner || isAncestor(node.id, owner)) continue
      expect(
        wire.samples.some((point) => within(point, node, 1.5)),
        `${wire.id} crosses ${node.id}`,
      ).toBe(false)
    }
  }

  const groups = new Map<string, Drawn['wires']>()
  const records = new Map(connections.map((connection) => [connection.id, connection]))
  for (const wire of drawn.wires) {
    const { owner, destination: { path, port, channels } } = records.get(wire.id)!
    if (owner !== path || channels === null || block(structure, path).storage?.[port] !== 'assembled_output') continue
    const key = JSON.stringify([path, port])
    groups.set(key, [...(groups.get(key) ?? []), wire])
  }
  const multiple = [...groups.values()].filter((group) => group.length > 1)
  expect(drawn.bars).toHaveLength(multiple.length)
  const atBars = drawn.bars.map((bar) => wiresAt(drawn, bar))
  for (const group of multiple) {
    expect(atBars.filter((routes) => group.every((wire) => routes.includes(wire)))).toHaveLength(1)
  }
  for (const wire of drawn.wires) {
    for (const dot of wire.junctions) {
      const routes = wiresAt(drawn, dot)
      expect(routes).toContain(wire)
      const fanOut = routes.some((other) => other !== wire &&
        other.source[0] === wire.source[0] && other.source[1] === wire.source[1])
      // Three incoming routes can meet on a fourth arm. Exact arm counts need unrounded layout points.
      const group = multiple.find((group) => group.includes(wire))
      const count = group?.filter((other) => routes.includes(other)).length ?? 0
      const intermediate = group && count >= 3 && count < group.length
      expect(fanOut || intermediate, `a dot on ${wire.id} marks fan-out or an intermediate assembly join`).toBe(true)
    }
  }

  drawn.nodes.forEach((a, index) => {
    for (const b of drawn.nodes.slice(index + 1)) {
      const [outer, inner] = isAncestor(a.id, b.id) ? [a, b] : isAncestor(b.id, a.id) ? [b, a] : []
      if (outer && inner) {
        // An expanded composite frames its children below its own heading.
        const heading = BLOCK.header * drawn.zoom
        const frame = { ...outer, y: outer.y + heading, height: outer.height - heading }
        expect(contains(frame, inner), `${outer.id} frames ${inner.id}`).toBe(true)
        continue
      }
      const apart = a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y
      expect(apart, `${a.id} overlaps ${b.id}`).toBe(true)
    }
  })
}

/**
 * The readability rules, as a list of what breaks them. Nothing is clipped: every
 * name lies inside the box that was sized for it. Nothing collides: no name, control,
 * range label, dot or wire is drawn over another's text. Every range label sits on a
 * straight run of the wire that carries it and reads as the document's own ranges.
 */
export function readabilityProblems(drawn: Drawn, structure: RawStructure, scene: Scene = ROOT_SCENE): string[] {
  const problems: string[] = []
  const { zoom } = drawn
  const nodes = new Map(drawn.nodes.map((node) => [node.id, node]))
  const connections = new Map(shownConnections(structure, scene).map((connection) => [connection.id, connection]))
  const named = (text: Drawn['texts'][number]) => `${text.role} "${text.text}" of ${text.node}`
  const dots: (Box & { name: string })[] = [
    ...drawn.ports.map(({ x, y, node, port }) => ({
      name: `the dot of ${node}.${port}`,
      x: x - 3.5 * zoom,
      y: y - 3.5 * zoom,
      width: 7 * zoom,
      height: 7 * zoom,
    })),
    ...drawn.wires.flatMap((wire) =>
      wire.junctions.map((junction) => ({ name: `a junction of ${wire.id}`, ...junction })),
    ),
  ]

  for (const [i, bar] of drawn.bars.entries()) {
    for (const other of drawn.bars.slice(i + 1)) if (overlap(bar, other)) problems.push('assembly bars overlap')
    for (const dot of dots) if (overlap(bar, dot)) problems.push(`an assembly bar overlaps ${dot.name}`)
    for (const button of drawn.buttons) if (overlap(bar, button)) problems.push('a bar covers a control')
  }
  const symbols = [...dots, ...drawn.bars.map((bar) => ({ name: 'an assembly bar', ...bar }))]

  // Nothing clipped.
  for (const text of drawn.texts) {
    const node = nodes.get(text.node)!
    // The outline takes the outermost two units of the box.
    const room = shrink(node, 2 * zoom)
    // An expanded composite keeps its name and class in the heading above its contents.
    if (node.expanded && text.role !== 'port') room.height = (BLOCK.header + BLOCK.inset) * zoom - 2 * zoom
    if (!contains(room, text)) problems.push(`${named(text)} leaves the room its block has for it`)
  }
  for (const label of drawn.labels) {
    if (!contains(label, label.ink)) problems.push(`"${label.text}" on ${label.wire} overflows its label`)
  }
  for (const button of drawn.buttons) {
    if (!contains(nodes.get(button.node)!, button)) problems.push(`the ${button.role} control leaves ${button.node}`)
  }

  // No collisions between names and controls.
  const marks = [
    ...drawn.texts.map((text) => ({ name: named(text), ...text })),
    ...drawn.buttons.map((button) => ({ name: `the ${button.role} control of ${button.node}`, ...button })),
  ]
  marks.forEach((a, index) => {
    // Two names that touch read as one word, so each keeps clear space around it.
    for (const b of marks.slice(index + 1)) {
      const gap = 'text' in a && 'text' in b ? CLEAR * zoom : 0
      if (overlap(a, b, gap)) problems.push(`${a.name} ${gap ? 'crowds' : 'overlaps'} ${b.name}`)
    }
  })
  for (const mark of marks) {
    // Only the block a name belongs to, and the composites that frame that block, may lie under it.
    for (const node of drawn.nodes) {
      if (node.id === mark.node || isAncestor(node.id, mark.node)) continue
      if (overlap(mark, node)) problems.push(`${mark.name} overlaps ${node.id}`)
    }
  }
  for (const text of drawn.texts) {
    for (const symbol of symbols) if (overlap(text, symbol)) problems.push(`${named(text)} overlaps ${symbol.name}`)
    for (const wire of drawn.wires) {
      if (wire.samples.some((point) => within(point, text))) problems.push(`${wire.id} runs through ${named(text)}`)
    }
  }

  // Range labels: the ones the document calls for, each on its own wire and in the clear.
  const expected = [...connections.values()].flatMap(({ id, source, destination }) => {
    const text = rangeLabel(source.channels, destination.channels)
    return text ? [[id, text]] : []
  })
  const shown = drawn.labels.map(({ wire, text }) => [wire, text])
  const order = (a: string[], b: string[]) => a[0]!.localeCompare(b[0]!)
  if (JSON.stringify(shown.sort(order)) !== JSON.stringify(expected.sort(order))) {
    problems.push(`the labels are ${JSON.stringify(shown)}, and the document's ranges are ${JSON.stringify(expected)}`)
  }
  drawn.labels.forEach((label, index) => {
    const name = `the label "${label.text}" of ${label.wire}`
    const middle = label.y + label.height / 2
    const carried = drawn.wires.find((wire) => wire.id === label.wire)
    // The wire enters one end of the label and leaves the other, along its center line.
    // Samples are one layout unit apart. Scale the endpoint tolerance with them.
    const under = carried?.samples.filter((point) => within(point, label, -zoom)) ?? []
    const xs = under.map((point) => point.x)
    if (
      under.length === 0 ||
      under.some((point) => Math.abs(point.y - middle) > 1.5 * zoom) ||
      Math.min(...xs) > label.x + zoom ||
      Math.max(...xs) < label.x + label.width - zoom
    ) {
      problems.push(`${name} is not on a straight run of its wire`)
    }
    for (const other of drawn.labels.slice(index + 1)) {
      if (overlap(label, other, 2 * zoom)) problems.push(`${name} touches the label of ${other.wire}`)
    }
    for (const wire of drawn.wires) {
      if (wire !== carried && wire.samples.some((point) => within(point, label, -zoom))) {
        problems.push(`${wire.id} runs under ${name}`)
      }
    }
    const owner = connections.get(label.wire)?.owner ?? ''
    for (const node of drawn.nodes) {
      if (node.id === owner || isAncestor(node.id, owner)) continue
      if (overlap(label, node)) problems.push(`${name} overlaps ${node.id}`)
    }
    for (const mark of marks) if (overlap(label, mark)) problems.push(`${name} overlaps ${mark.name}`)
    for (const symbol of symbols) if (overlap(label, symbol)) problems.push(`${name} overlaps ${symbol.name}`)
  })
  return problems
}
