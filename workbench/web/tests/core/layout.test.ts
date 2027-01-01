import { describe, expect, test, vi } from 'vitest'
import { projectScope } from '../../src/core/scene'
import { readStructure } from '../../src/core/structure'
import { boundaryId, scopeDrawings, type Drawing, type DrawnNode, type Point } from '../../src/layout/drawing'
import { elkLayered } from '../../src/layout/elk'
import { BLOCK, BOUNDARY, FONTS, LABEL, sizeScene, type TextMeasure } from '../../src/layout/metrics'
import { panToShow, showsNode } from '../../src/layout/viewport'
import { FIXTURES, loadFixture, scopes, type FixtureName } from '../fixtures'

// Node has no fonts. A fixed advance per character is enough to exercise the rules.
const measure: TextMeasure = (text, font) => text.length * (font === FONTS.title ? 8 : 7)
const sized = (name: FixtureName, scope?: string) =>
  sizeScene(projectScope(readStructure(loadFixture(name)), scope), measure)
const layout = elkLayered()
const everyScope = FIXTURES.flatMap((name) => scopes(loadFixture(name)).map((scope) => [name, scope] as const))

describe('sizeScene', () => {
  test('a block is wide enough for its names and tall enough for its ports', () => {
    const check = sized('ddc').nodes.find((node) => node.id === 'root/check')!
    expect(check).toMatchObject({ kind: 'block', title: 'check', subtitle: 'PeakCheck', composite: false })
    // psd0 and offset_hz share the first row, with the gutter between them.
    expect(check.width).toBe(4 * 7 + 9 * 7 + BLOCK.gutter + 2 * BLOCK.padding)
    expect(check.height).toBe(BLOCK.header + 3 * BLOCK.row + BLOCK.footer)
    expect(check.ports).toEqual([
      { name: 'psd0', side: 'in', x: 0, y: BLOCK.header + 0.5 * BLOCK.row },
      { name: 'psd1', side: 'in', x: 0, y: BLOCK.header + 1.5 * BLOCK.row },
      { name: 'psd2', side: 'in', x: 0, y: BLOCK.header + 2.5 * BLOCK.row },
      { name: 'offset_hz', side: 'out', x: check.width, y: BLOCK.header + 0.5 * BLOCK.row },
    ])
  })

  test('a long definition name widens its block and a short block keeps the minimum width', () => {
    const { nodes } = sized('ber-bpsk-viewer')
    const viewer = nodes.find((node) => node.id === 'root/viewer')!
    expect(viewer.width).toBe('ConstellationViewer'.length * 7 + 2 * BLOCK.padding)
    expect(nodes.find((node) => node.id === 'root/chan')!.width).toBe(BLOCK.minWidth)
  })

  test('a wire with a channel range gets one label sized for its text', () => {
    const labels = sized('ddc').wires.flatMap((wire) => (wire.label ? [wire.label] : []))
    expect(labels).toEqual(
      ['[0:2]', '[2:4]', '[4:6]'].map((text) => ({ text, width: 5 * 7 + 2 * LABEL.padding, height: LABEL.height })),
    )
  })

  test("the scope's own ports become nodes that face the blocks inside", () => {
    const graph = sized('ddc', 'root/dut')
    const input = boundaryId('root/dut', 'input', 'x')
    const output = boundaryId('root/dut', 'output', 'bands')
    expect(graph.nodes.map((node) => node.id)).toEqual([
      input,
      'root/dut/ddc0',
      'root/dut/ddc1',
      'root/dut/ddc2',
      output,
    ])
    expect(graph.nodes[0]).toMatchObject({ kind: 'input', title: 'x', height: BOUNDARY.height })
    expect(graph.nodes[0]!.ports).toEqual([
      { name: 'x', side: 'out', x: graph.nodes[0]!.width, y: BOUNDARY.height / 2 },
    ])
    expect(graph.nodes.at(-1)!.ports).toEqual([{ name: 'bands', side: 'in', x: 0, y: BOUNDARY.height / 2 }])
    expect(graph.wires.filter((wire) => wire.source.node === input)).toHaveLength(3)
    expect(graph.wires.filter((wire) => wire.destination.node === output).map((wire) => wire.label?.text)).toEqual([
      '→ [0:2]',
      '→ [2:4]',
      '→ [4:6]',
    ])
  })

  test('a wire with a range on both ends shows them in signal order', () => {
    const document = readStructure(loadFixture('ddc'))
    const resolved = (value: number) => ({ kind: 'resolved', value }) as const
    const wire = document.description.connections[0]!
    wire.source.channels = { start: resolved(0), stop: resolved(1) }
    wire.destination.channels = { start: resolved(1), stop: resolved(2) }
    const scene = projectScope(document)
    expect(sizeScene(scene, measure).wires[0]!.label?.text).toBe('[0:1] → [1:2]')
  })

  test('whole ports need no label and unresolved bounds remain visible', () => {
    const document = readStructure(loadFixture('ddc'))
    expect(sizeScene(projectScope(document), measure).wires[0]!.label).toBeNull()
    document.description.connections[0]!.source.channels = {
      start: { kind: 'invalid', type: 'builtins.object' },
      stop: { kind: 'symbol', name: 'C' },
    }
    expect(sizeScene(projectScope(document), measure).wires[0]!.label?.text).toBe('[?:C]')
  })
})

const inside = (point: Point, node: DrawnNode, margin: number) =>
  point.x > node.x + margin &&
  point.x < node.x + node.width - margin &&
  point.y > node.y + margin &&
  point.y < node.y + node.height - margin

/** Points every two units along a route of straight runs. */
function walk(points: Point[]): Point[] {
  const samples: Point[] = []
  points.slice(1).forEach((to, index) => {
    const from = points[index]!
    const steps = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y) / 2))
    for (let step = 0; step <= steps; step++) {
      samples.push({ x: from.x + ((to.x - from.x) * step) / steps, y: from.y + ((to.y - from.y) * step) / steps })
    }
  })
  return samples
}

function portPoint(drawing: Drawing, end: { node: string; port: string }): Point {
  const node = drawing.nodes.find((candidate) => candidate.id === end.node)!
  const port = node.ports.find((candidate) => candidate.name === end.port)!
  return { x: node.x + port.x, y: node.y + port.y }
}

describe('elkLayered', () => {
  test.each(everyScope)(
    '%s %s is laid out without overlaps, with every wire on its ports and clear of blocks',
    async (name, scope) => {
      const graph = sized(name, scope)
      const drawing = await layout(graph)

      expect(drawing.nodes.map(({ x: _x, y: _y, ...node }) => node)).toEqual(graph.nodes)
      expect(drawing.wires.map((wire) => wire.id)).toEqual(graph.wires.map((wire) => wire.id))
      for (const node of drawing.nodes) {
        expect(node.x).toBeGreaterThanOrEqual(0)
        expect(node.y).toBeGreaterThanOrEqual(0)
        expect(node.x + node.width).toBeLessThanOrEqual(drawing.width)
        expect(node.y + node.height).toBeLessThanOrEqual(drawing.height)
      }
      drawing.nodes.forEach((a, index) => {
        for (const b of drawing.nodes.slice(index + 1)) {
          const apart = a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y
          expect(apart, `${a.id} overlaps ${b.id}`).toBe(true)
        }
      })
      for (const wire of drawing.wires) {
        expect(wire.points[0]).toEqual(portPoint(drawing, wire.source))
        expect(wire.points.at(-1)).toEqual(portPoint(drawing, wire.destination))
        wire.points.slice(1).forEach((to, index) => {
          const from = wire.points[index]!
          expect(from.x === to.x || from.y === to.y, `${wire.id} has a slanted run`).toBe(true)
        })
        const samples = walk(wire.points)
        for (const node of drawing.nodes) {
          expect(
            samples.some((point) => inside(point, node, 1)),
            `${wire.id} crosses ${node.id}`,
          ).toBe(false)
        }
        for (const junction of wire.junctions) {
          expect(samples.some((point) => Math.hypot(point.x - junction.x, point.y - junction.y) <= 1)).toBe(true)
        }
        if (wire.label) {
          const center = { x: wire.label.x + wire.label.width / 2, y: wire.label.y + wire.label.height / 2 }
          const distance = (points: Point[]) =>
            Math.min(...walk(points).map((point) => Math.hypot(point.x - center.x, point.y - center.y)))
          // The label sits on its own wire, and no other wire runs under it.
          expect(distance(wire.points)).toBeLessThanOrEqual(1.5)
          for (const other of drawing.wires) {
            if (other !== wire)
              expect(distance(other.points), `${other.id} runs under the label of ${wire.id}`).toBeGreaterThan(
                LABEL.height / 2,
              )
          }
          for (const node of drawing.nodes) expect(inside(center, node, 0)).toBe(false)
        }
      }
    },
  )

  test('blocks keep the order the script registered them in', async () => {
    const drawing = await layout(sized('ddc'))
    const at = (path: string) => drawing.nodes.find((node) => node.id === path)!
    // Signal flow runs left to right.
    expect(at('root/stim').x).toBeLessThan(at('root/dut').x)
    expect(at('root/dut').x).toBeLessThan(at('root/scope1').x)
    expect(at('root/scope1').x).toBeLessThan(at('root/check').x)
    // Parallel branches stack in registration order.
    expect(at('root/scope0').y).toBeLessThan(at('root/scope1').y)
    expect(at('root/scope1').y).toBeLessThan(at('root/scope2').y)
  })

  test("a scope's inputs enter on the left and its outputs leave on the right", async () => {
    const drawing = await layout(sized('ddc', 'root/dut'))
    const blocks = drawing.nodes.filter((node) => node.kind === 'block')
    const input = drawing.nodes.find((node) => node.kind === 'input')!
    const output = drawing.nodes.find((node) => node.kind === 'output')!
    for (const node of blocks) {
      expect(input.x + input.width).toBeLessThan(node.x)
      expect(output.x).toBeGreaterThan(node.x + node.width)
    }
  })

  test('the same graph always gives the same drawing, as plain data', async () => {
    const graph = sized('ber-qpsk-viewer')
    const drawing = await layout(graph)
    expect(await elkLayered()(structuredClone(graph))).toEqual(drawing)
    expect(JSON.parse(JSON.stringify(drawing))).toEqual(drawing)
  })

  test('a scope with nothing to show gives an empty drawing', async () => {
    const drawing = await layout({ scope: 'root', nodes: [], wires: [] })
    expect(drawing).toMatchObject({ scope: 'root', nodes: [], wires: [], assemblies: [] })
  })
})

describe('scopeDrawings', () => {
  test('returning to a cached scope supersedes a layout still in flight', async () => {
    const root = await layout(sized('ddc'))
    const dut = await layout(sized('ddc', 'root/dut'))
    let finish!: (drawing: Drawing) => void
    const pending = new Promise<Drawing>((resolve) => {
      finish = resolve
    })
    const draw = vi.fn((scope: string) => (scope === 'root' ? Promise.resolve(root) : pending))
    const request = scopeDrawings(draw)

    expect(await request('root')).toBe(root)
    const firstVisit = request('root/dut')
    expect(await request('root')).toBe(root)
    finish(dut)
    expect(await firstVisit).toBeUndefined()
    expect(await request('root/dut')).toBe(dut)
    expect(draw.mock.calls).toEqual([['root', []], ['root/dut', []]])
  })

  test('only an error for the current scope reaches the page', async () => {
    const root = await layout(sized('ddc'))
    let fail!: (error: Error) => void
    const pending = new Promise<Drawing>((_, reject) => {
      fail = reject
    })
    const request = scopeDrawings((scope) => (scope === 'root' ? Promise.resolve(root) : pending))

    const firstVisit = request('root/dut')
    expect(await request('root')).toBe(root)
    fail(new Error('layout failed'))
    expect(await firstVisit).toBeUndefined()
    await expect(request('root/dut')).rejects.toThrow('layout failed')
  })
})

describe('viewport', () => {
  const node: DrawnNode = {
    id: 'root/a',
    kind: 'block',
    title: 'a',
    subtitle: 'A',
    composite: true,
    x: 100,
    y: 50,
    width: 120,
    height: 80,
    ports: [],
  }
  const drawing: Drawing = { scope: 'root', width: 400, height: 300, nodes: [node], wires: [], assemblies: [] }
  const area = { x: 48, y: 0, width: 752, height: 580 }

  test('a view shows a node when any part of it is inside the area', () => {
    expect(showsNode(drawing, { x: 0, y: 0, zoom: 1 }, area)).toBe(true)
    // One pixel of the right edge is left of the area's far side.
    expect(showsNode(drawing, { x: 699, y: 0, zoom: 1 }, area)).toBe(true)
    expect(showsNode(drawing, { x: 700, y: 0, zoom: 1 }, area)).toBe(false)
    expect(showsNode(drawing, { x: 0, y: -130, zoom: 1 }, area)).toBe(false)
    // The drawing's own extent says nothing: its nodes do.
    expect(showsNode(drawing, { x: -200, y: 0, zoom: 1 }, area)).toBe(false)
    expect(showsNode(drawing, { x: 0, y: -129, zoom: 2 }, area)).toBe(true)
    expect(showsNode({ ...drawing, nodes: [] }, { x: 0, y: 0, zoom: 1 }, area)).toBe(false)
  })

  test('a node in full view stays where it is', () => {
    expect(panToShow(node, { x: 0, y: 0, zoom: 1 }, area, 8)).toBeNull()
    // Touching the edge still shows all of it.
    expect(panToShow(node, { x: -52, y: -50, zoom: 1 }, area, 8)).toBeNull()
  })

  test('a node out of view moves the least distance that shows all of it, clear of the edge', () => {
    expect(panToShow(node, { x: -400, y: 0, zoom: 1 }, area, 8)).toEqual({ x: -44, y: 0, zoom: 1 })
    expect(panToShow(node, { x: 0, y: -400, zoom: 1 }, area, 8)).toEqual({ x: 0, y: -42, zoom: 1 })
    expect(panToShow(node, { x: 900, y: 700, zoom: 1 }, area, 8)).toEqual({ x: 572, y: 442, zoom: 1 })
    // At twice the size the same node is 240 by 160.
    expect(panToShow(node, { x: 900, y: 0, zoom: 2 }, area, 8)).toEqual({ x: 352, y: 0, zoom: 2 })
  })

  test('a node larger than the area keeps its top left corner in view', () => {
    const small = { x: 48, y: 0, width: 100, height: 60 }
    expect(panToShow(node, { x: 300, y: 200, zoom: 1 }, small, 8)).toEqual({ x: -44, y: -42, zoom: 1 })
    expect(panToShow(node, { x: -44, y: -42, zoom: 1 }, small, 8)).toBeNull()
  })

  test('a node that just fits takes priority over the focus margin on each axis', () => {
    // At twice the size this node has three pixels to spare horizontally and none vertically.
    const tight = { x: 48, y: 0, width: 243, height: 160 }
    const centred = { x: -150.5, y: -100, zoom: 2 }
    expect(panToShow(node, { x: 0, y: -200, zoom: 2 }, tight, 8)).toEqual(centred)
    expect(panToShow(node, { x: -300, y: -99.75, zoom: 2 }, tight, 8)).toEqual(centred)
    expect(panToShow(node, centred, tight, 8)).toBeNull()
  })
})

describe('inline layout', () => {
  const model = readStructure(loadFixture('ddc'))
  const dut = 'root/dut'
  const branch = dut + '/ddc1'
  const draw = (expanded: readonly string[]) => layout(sizeScene(projectScope(model, 'root', expanded), measure))

  test.each([[dut], [dut, branch], [dut, branch, dut + '/ddc0', dut + '/ddc2']].map((expanded) => ({ expanded })))(
    'every route meets both named ports with $expanded visible',
    async ({ expanded }) => {
      const drawing = await draw(expanded)
      const byId = new Map(drawing.nodes.map((node) => [node.id, node]))
      expect(drawing.nodes.filter((node) => node.expanded).map((node) => node.id).sort()).toEqual([...expanded].sort())
      const owners = ['root', ...expanded]
      expect(drawing.wires).toHaveLength(model.description.connections.filter((w) => owners.includes(w.owner)).length)
      for (const node of drawing.nodes) {
        const parent = byId.get(node.id.slice(0, node.id.lastIndexOf('/')))
        if (!parent) continue
        expect(node.x).toBeGreaterThan(parent.x)
        expect(node.y).toBeGreaterThanOrEqual(parent.y + BLOCK.header)
        expect(node.x + node.width).toBeLessThan(parent.x + parent.width)
        expect(node.y + node.height).toBeLessThan(parent.y + parent.height)
      }
      for (const wire of drawing.wires) {
        for (const [end, point] of [[wire.source, wire.points[0]!], [wire.destination, wire.points.at(-1)!]] as const) {
          const node = byId.get(end.node)!
          const port = node.ports.find((p) => p.name === end.port)!
          expect(point.x, wire.id).toBeCloseTo(node.x + port.x)
          expect(point.y, wire.id).toBeCloseTo(node.y + port.y)
          expect(port.x).toBeCloseTo(port.side === 'in' ? 0 : node.width)
        }
      }
    },
  )

  test('an expanded block reserves its heading above both columns of port names', async () => {
    const scene = projectScope(model, 'root', [dut])
    const frame = scene.blocks.find((block) => block.path === dut)!
    // Unconnected ports are spread across the full height of a small container.
    scene.wires = []
    frame.contents!.wires = []
    frame.contents!.blocks = frame.contents!.blocks.slice(0, 1)
    frame.name = 'LongCompositeName'.repeat(5)
    for (let i = 0; i < 5; i++) {
      frame.inputs.push('input' + i)
      frame.outputs.push('output' + i)
    }
    frame.contents!.inputs = frame.inputs
    frame.contents!.outputs = frame.outputs
    const graph = sizeScene(scene, measure)
    const drawing = await layout(graph)
    const node = drawing.nodes.find((block) => block.id === dut)!
    expect(node.width).toBeGreaterThanOrEqual(graph.nodes.find((block) => block.id === dut)!.width)
    for (const side of ['in', 'out']) {
      let previous = BLOCK.header + BLOCK.inset
      for (const port of node.ports.filter((p) => p.side === side)) {
        expect(port.y - previous).toBeGreaterThanOrEqual(BLOCK.row - 0.01)
        previous = port.y
      }
    }
  })

  test('a cached collapse supersedes a pending expansion or another hit in the same scope', async () => {
    const request = scopeDrawings((_scope, expanded) => draw(expanded))
    const closed = await request('root')
    const pending = request('root', [dut])
    expect(await request('root')).toBe(closed)
    expect(await pending).toBeUndefined()
    const hit = request('root', [dut])
    expect(await request('root')).toBe(closed)
    expect(await hit).toBeUndefined()
  })

  test('cache keys ignore hidden descendants and toggle order, and hits refresh recency', async () => {
    const compute = vi.fn((_scope: string, expanded: readonly string[]) => draw(expanded))
    const request = scopeDrawings(compute, 2)
    const closed = await request('root')
    expect(await request('root', [branch])).toBe(closed)
    const open = await request('root', [dut, branch])
    expect(open).not.toBe(closed)
    expect(await request('root', [branch, dut])).toBe(open)
    await request('root')
    await request('root', [dut])
    expect(await request('root')).toBe(closed)
    expect(await request('root', [dut, branch])).not.toBe(open)
    expect(compute).toHaveBeenCalledTimes(4)
  })
})

test.each(['ber-bpsk', 'ber-qpsk-viewer'] as const)('%s keeps the main signal chain straight', async (name) => {
  const { wires } = await layout(sized(name))
  const side = new Set(['root/delay', 'root/viewer'])
  const chain = wires.filter((wire) => !side.has(wire.source.node) && !side.has(wire.destination.node))
  expect(chain).toHaveLength(6)
  for (const wire of chain) expect(wire.points).toHaveLength(2)
})

// Derive joins from the exact routes, independently of the junctions reported by ELK.
// These fixtures have one assembled output. Ignore wires to readers crossing its routes.
function assemblyJoins(contributors: Drawing['wires']) {
  const bends = contributors.flatMap((wire) => wire.points.slice(1, -1))
  const unique = new Map(bends.map((p) => [[p.x, p.y].join(), p]))
  const joins = []
  for (const point of unique.values()) {
    const arms = new Set<string>()
    let routes = 0
    for (const wire of contributors) {
      let through = false
      wire.points.slice(1).forEach((b, i) => {
        const a = wire.points[i]!
        if (point.x < Math.min(a.x, b.x) || point.x > Math.max(a.x, b.x)) return
        if (point.y < Math.min(a.y, b.y) || point.y > Math.max(a.y, b.y)) return
        through = true
        for (const end of [a, b]) {
          if (end.x !== point.x || end.y !== point.y)
            arms.add([Math.sign(end.x - point.x), Math.sign(end.y - point.y)].join())
        }
      })
      if (through) routes++
    }
    if (arms.size >= 3) joins.push({ point, arms: arms.size, final: routes === contributors.length })
  }
  return joins
}

describe('assembly routing', () => {
  const bank = 'root/bank'
  for (const fixture of ['bank-1', 'bank-2', 'bank-5', 'bank-8'] as const) {
    test(`${fixture}: only the common join gets a bar and fan-out keeps its dot`, async () => {
      const model = readStructure(loadFixture(fixture))
      for (const [scope, expanded] of [['root', [bank]], [bank, []]] as const) {
        const { wires, assemblies } = await layout(sizeScene(projectScope(model, scope, expanded), measure))
        const contributors = wires.filter((wire) => wire.assembly)
        expect(contributors).toHaveLength(Number(fixture.slice(5)))
        expect(wires.flatMap((wire) => wire.junctions)).toHaveLength(fixture === 'bank-8' ? 1 : 0)
        if (fixture === 'bank-1') {
          expect(assemblies).toEqual([])
          continue
        }
        expect(assemblies).toHaveLength(1)
        const bar = assemblies[0]!
        expect(bar).toMatchObject({ path: bank, port: 'bands' })
        const on = (point: Point, wire: Drawing['wires'][number]) =>
          walk(wire.points).some((p) => Math.hypot(point.x - p.x, point.y - p.y) <= 1)
        expect(contributors.every((wire) => on(bar, wire))).toBe(true)
        for (const dot of wires.flatMap((wire) => wire.junctions)) {
          expect(wires.filter((wire) => on(dot, wire)).map((wire) => wire.source.node))
            .toEqual([bank + '/source0', bank + '/source0'])
        }

        const intermediate = assemblyJoins(contributors).filter((join) => !join.final)
        for (const join of intermediate) expect(join.arms).toBe(3)
        if (fixture === 'bank-2') expect(intermediate).toHaveLength(0)
        else expect(intermediate.length).toBeGreaterThan(0)
      }
    })
  }

  test.each([
    { scope: 'root', expanded: [bank], intermediate: 4, final: 3 },
    { scope: bank, expanded: [], intermediate: 3, final: 4 },
  ])('chained bank in $scope: only intermediate four-way joins get dots', async (view) => {
    const model = readStructure(loadFixture('chained-bank'))
    const { wires, assemblies } = await layout(sizeScene(projectScope(model, view.scope, view.expanded), measure))
    const contributors = wires.filter((wire) => wire.assembly)
    expect(contributors).toHaveLength(4)
    const joins = assemblyJoins(contributors)
    // Fail if a placement change stops exercising either side of the rule.
    expect(joins.filter((join) => !join.final).map((join) => join.arms)).toEqual([view.intermediate])
    expect(joins.filter((join) => join.final).map((join) => join.arms)).toEqual([view.final])
    expect(assemblies).toEqual([{ path: bank, port: 'bands', ...joins.find((join) => join.final)!.point }])
    const dots = wires.flatMap((wire) => wire.junctions)
    for (const { point, arms, final } of joins) {
      const here = dots.filter((dot) => dot.x === point.x && dot.y === point.y)
      expect(here).toHaveLength(!final && arms === 4 ? 1 : 0)
    }
  })

  test.each([
    ['ddc', '[0:2]'],
    ['middle-band', '[2:4]'],
  ] as const)('%s: first contribution is straight even when its rows have no reader', async (name, read) => {
    const model = readStructure(loadFixture(name))
    const dut = 'root/dut'
    for (const expanded of [[dut], [dut, ...[0, 1, 2].map((i) => dut + '/ddc' + i)]]) {
      const { wires } = await layout(sizeScene(projectScope(model, 'root', expanded), measure))
      const straight = wires.filter((wire) => wire.points.length === 2)
      const into = straight.filter((wire) => wire.assembly)
      const out = straight.filter((wire) => wire.source.node === dut && wire.source.port === 'bands')
      expect(into.map((wire) => wire.label?.text)).toEqual(['→ [0:2]'])
      // A straight reader is a placement preference. Its selection still follows the recorded rows.
      expect(out.map((wire) => wire.label?.text)).toEqual([read])
    }
  })
})
