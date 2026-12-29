// Compare Chrome's geometry with the exported document in both the frame and the launched page.
import { expect, test, type Frame, type Page } from '@playwright/test'
import { block, loadFixture, ownedConnections, portNames, type FixtureName, type RawStructure } from '../fixtures'
import { TOPOLOGIES, workbenchUrl } from './launchers'

const HARNESS = `http://127.0.0.1:${process.env.HARNESS_PORT}/tests/browser/harness.html`

interface Box {
  x: number
  y: number
  width: number
  height: number
}
interface Point {
  x: number
  y: number
}
interface Drawn {
  viewport: { width: number; height: number }
  controls: Box
  nodes: (Box & { id: string })[]
  ports: (Point & { node: string; port: string })[]
  wires: { id: string; source: [string, string]; destination: [string, string]; samples: Point[] }[]
  labels: (Box & { wire: string; text: string })[]
}

/** Read the drawn geometry from the frame's own document, in CSS pixels of the frame. */
function read(frame: Frame): Promise<Drawn> {
  return frame.evaluate(() => {
    const box = (element: Element) => {
      const { x, y, width, height } = element.getBoundingClientRect()
      return { x, y, width, height }
    }
    return {
      viewport: { width: innerWidth, height: innerHeight },
      controls: box(document.querySelector('.react-flow__controls')!),
      nodes: [...document.querySelectorAll<HTMLElement>('[data-node]')].map((element) => ({
        id: element.dataset.node!,
        ...box(element),
      })),
      ports: [...document.querySelectorAll<HTMLElement>('[data-port]')].map((element) => {
        const { x, y, width, height } = box(element)
        const node = element.closest<HTMLElement>('[data-node]')!.dataset.node!
        return { node, port: element.dataset.port!, x: x + width / 2, y: y + height / 2 }
      }),
      wires: [...document.querySelectorAll<SVGPathElement>('path[data-wire]')].map((path) => {
        const toScreen = path.getScreenCTM()!
        const length = path.getTotalLength()
        const samples = []
        for (let along = 0; along < length; along += 2) samples.push(path.getPointAtLength(along))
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
        }
      }),
      labels: [...document.querySelectorAll<SVGGElement>('[data-label]')].map((group) => ({
        wire: group.dataset.label!,
        text: group.textContent!,
        ...box(group.querySelector('rect')!),
      })),
    }
  })
}

const within = (point: Point, area: Box, margin = 0) =>
  point.x > area.x + margin &&
  point.x < area.x + area.width - margin &&
  point.y > area.y + margin &&
  point.y < area.y + area.height - margin

function expectVisible({ viewport, controls, nodes, labels, wires }: Drawn) {
  const inView = ({ x, y }: Point) => x >= 0 && y >= 0 && x <= viewport.width && y <= viewport.height
  expect(nodes.length).toBeGreaterThan(0)
  for (const box of [...nodes, ...labels]) {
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

/**
 * Wait until the view has drawn the scope, fitted it into the frame and come to rest.
 * A drawing can be wholly visible before its fit has centered it, so two readings a
 * frame apart must agree.
 */
async function settled(page: Page, structure: RawStructure, scope = 'root'): Promise<Drawn> {
  const frame = page.frames().at(-1)!
  let drawn!: Drawn
  await expect(async () => {
    const earlier = await read(frame)
    await frame.evaluate(() => new Promise((next) => requestAnimationFrame(() => requestAnimationFrame(next))))
    drawn = await read(frame)
    expect(drawn.wires).toHaveLength(ownedConnections(structure, scope).length)
    expectVisible(drawn)
    expect(drawn.nodes).toEqual(earlier.nodes)
  }).toPass({ timeout: 10_000 })
  return drawn
}

async function open(page: Page, name: FixtureName, scope = 'root'): Promise<RawStructure> {
  const structure = loadFixture(name)
  await page.goto(HARNESS)
  await page.evaluate(({ structure, scope }) => window.harness.open(structure, scope), { structure, scope })
  return structure
}

/** The pass criteria of the first diagram, for the root scope of one document. */
function expectRootDrawn(drawn: Drawn, structure: RawStructure) {
  const children = block(structure, 'root').children
  expect(drawn.nodes.map((node) => node.id).sort()).toEqual([...children].sort())

  // Ports are drawn on the block's edges, top to bottom in declaration order.
  for (const node of drawn.nodes) {
    const ports = drawn.ports.filter((port) => port.node === node.id).sort((a, b) => a.y - b.y)
    const inputs = ports.filter((port) => Math.abs(port.x - node.x) < 1)
    const outputs = ports.filter((port) => Math.abs(port.x - (node.x + node.width)) < 1)
    expect(inputs.map((port) => port.port)).toEqual(portNames(structure, node.id, 'In'))
    expect(outputs.map((port) => port.port)).toEqual(portNames(structure, node.id, 'Out'))
    expect(inputs.length + outputs.length).toBe(ports.length)
  }

  // Every recorded connection of the scope is one wire, and nothing else is.
  const key = (source: [string, string], destination: [string, string]) =>
    `${source.join('.')} → ${destination.join('.')}`
  expect(drawn.wires.map((wire) => key(wire.source, wire.destination)).sort()).toEqual(
    ownedConnections(structure, 'root')
      .map(({ source, destination }) => key([source.path, source.port], [destination.path, destination.port]))
      .sort(),
  )

  for (const wire of drawn.wires) {
    const port = ([node, name]: [string, string]) =>
      drawn.ports.find((candidate) => candidate.node === node && candidate.port === name)!
    const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
    expect(distance(wire.samples[0]!, port(wire.source)), `${wire.id} starts on its source port`).toBeLessThan(1)
    expect(
      distance(wire.samples.at(-1)!, port(wire.destination)),
      `${wire.id} ends on its destination port`,
    ).toBeLessThan(1)
    for (const node of drawn.nodes) {
      expect(
        wire.samples.some((point) => within(point, node, 1.5)),
        `${wire.id} crosses ${node.id}`,
      ).toBe(false)
    }
  }

  drawn.nodes.forEach((a, index) => {
    for (const b of drawn.nodes.slice(index + 1)) {
      const apart = a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y
      expect(apart, `${a.id} overlaps ${b.id}`).toBe(true)
    }
  })
}

let problems: string[]
test.beforeEach(({ page }) => {
  problems = []
  page.on('pageerror', (error) => problems.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') problems.push(message.text())
  })
})
test.afterEach(() => {
  expect(problems, 'the page and its frame reported no error or warning').toEqual([])
})

for (const name of TOPOLOGIES) {
  test(`${name}: the frame draws every block and wire on its ports and in the clear`, async ({ page }) => {
    const structure = await open(page, name)
    expectRootDrawn(await settled(page, structure), structure)
  })

  test(`${name}: the launcher draws every block and wire on its ports and in the clear`, async ({ page }) => {
    const structure = loadFixture(name)
    await page.goto(workbenchUrl(name))
    expectRootDrawn(await settled(page, structure), structure)
  })
}

test('the DDC shows each channel range on the wire that carries it', async ({ page }) => {
  const structure = await open(page, 'ddc')
  const drawn = await settled(page, structure)
  const carried = Object.fromEntries(drawn.wires.map((wire) => [wire.id, wire]))
  expect(drawn.labels.map((label) => [label.text, carried[label.wire]!.destination[0]])).toEqual([
    ['[0:2]', 'root/scope0'],
    ['[2:4]', 'root/scope1'],
    ['[4:6]', 'root/scope2'],
  ])
  for (const label of drawn.labels) {
    const center = { x: label.x + label.width / 2, y: label.y + label.height / 2 }
    const offset = Math.min(
      ...carried[label.wire]!.samples.map((point) => Math.hypot(point.x - center.x, point.y - center.y)),
    )
    expect(offset).toBeLessThan(2)
  }
})

test('inside dut the labels show where each whole source goes on bands', async ({ page }) => {
  const structure = await open(page, 'ddc', 'root/dut')
  const drawn = await settled(page, structure, 'root/dut')
  const carried = Object.fromEntries(drawn.wires.map((wire) => [wire.id, wire]))
  expect(drawn.labels.map(({ wire, text }) => [carried[wire]!.source[0], text])).toEqual([
    ['root/dut/ddc0', 'all → [0:2]'],
    ['root/dut/ddc1', 'all → [2:4]'],
    ['root/dut/ddc2', 'all → [4:6]'],
  ])
})

// These return paths and their labels extend well past the two blocks.
function feedback(): RawStructure {
  const raw = loadFixture('time-domain')
  const children = ['root/a', 'root/b']
  const ports = [0, 1, 2, 3]
  // Real records supply the fields this check does not care about, which the page still requires.
  const shell = block(raw, 'root')
  const port = block(raw, 'root/tone').declarations.find((declaration) => declaration.kind === 'Out')!
  const named = (qualname: string) => ({ ...shell.definition, qualname })
  const declarations = [
    ...ports.map((i) => ({ ...port, name: `x${i}`, kind: 'In' })),
    ...ports.map((i) => ({ ...port, name: `y${i}`, kind: 'Out' })),
  ]
  raw.description.blocks = [
    { ...shell, definition: named('Feedback'), children, declarations: [] },
    ...children.map((path) => ({ ...shell, path, definition: named('Bank'), children: [], declarations })),
  ]
  const channels = { start: { kind: 'resolved', value: 0 }, stop: { kind: 'resolved', value: 1 } }
  raw.description.connections = children.flatMap((path, index) =>
    ports.map((i) => ({
      owner: 'root',
      source: { path, port: `y${i}`, channels },
      destination: { path: children[1 - index]!, port: `x${i}`, channels: null },
    })),
  )
  return raw
}

test('Fit includes feedback wires and channel labels on open, after zoom and on resize', async ({ page }) => {
  const structure = feedback()
  await page.goto(HARNESS)
  await page.evaluate(async (data) => {
    await window.harness.open(data)
    window.harness.resize(520, 360)
  }, structure)
  const start = await settled(page, structure)
  expect(start.labels).toHaveLength(8)
  const frame = page.frames().at(-1)!
  await frame.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(async () => (await read(frame)).nodes[0]!.width).toBeGreaterThan(start.nodes[0]!.width)
  await frame.getByRole('button', { name: /fit view/i }).click()
  expect((await settled(page, structure)).nodes).toEqual(start.nodes)
  await page.evaluate(() => window.harness.resize(520, 200))
  const short = await settled(page, structure)
  expect(short.labels).toHaveLength(8)
  expect(short.nodes[0]!.width).toBeLessThan(start.nodes[0]!.width)
})

test('Fit can shrink a wide diagram below ten percent without hiding it behind the controls', async ({ page }) => {
  const structure = loadFixture('time-domain')
  const first = block(structure, 'root').children[0]!
  block(structure, first).definition.qualname = 'W'.repeat(1500)
  await page.goto(HARNESS)
  await page.evaluate(async (data) => {
    await window.harness.open(data)
    window.harness.resize(520, 160)
  }, structure)
  const drawn = await settled(page, structure)
  const frame = page.frames().at(-1)!
  const unscaled = await frame.locator(`[data-node="${first}"]`).evaluate((node) => node.clientWidth)
  const scale = drawn.nodes.find((node) => node.id === first)!.width / unscaled
  expect(scale).toBeGreaterThan(0)
  expect(scale).toBeLessThan(0.1)
})

test('the view fits again when its frame is resized', async ({ page }) => {
  const structure = await open(page, 'ddc')
  const wide = await settled(page, structure)
  await page.evaluate(() => window.harness.resize(520, 360))
  let narrow!: Drawn
  await expect(async () => {
    narrow = await settled(page, structure)
    expect(narrow.viewport).toEqual({ width: 520, height: 360 })
    expect(narrow.nodes[0]!.width).toBeLessThan(wide.nodes[0]!.width)
  }).toPass()
  expectRootDrawn(narrow, structure)
})

test('the view is rebuilt in a new frame from a JSON copy and draws the same', async ({ page }) => {
  const structure = await open(page, 'ber-bpsk-viewer')
  const before = await settled(page, structure)
  const firstFrame = page.frames().at(-1)!

  expect(await page.evaluate(() => window.harness.rebuild()), 'destroy leaves nothing in the old host').toBe(0)
  expect(page.frames().at(-1)).not.toBe(firstFrame)
  const after = await settled(page, structure)
  expectRootDrawn(after, structure)
  expect(after.nodes.map(({ id }) => id)).toEqual(before.nodes.map(({ id }) => id))
  after.nodes.forEach((node, index) => {
    for (const side of ['x', 'y', 'width', 'height'] as const)
      expect(node[side]).toBeCloseTo(before.nodes[index]![side], 0)
  })
})

test('the same view takes a new drawing and shows all of it', async ({ page }) => {
  const structure = await open(page, 'ddc')
  await settled(page, structure)
  await page.evaluate((document) => window.harness.update(document, 'root/dut/ddc1'), structure)
  const inside = await settled(page, structure, 'root/dut/ddc1')
  expect(inside.nodes.map((node) => node.id).filter((id) => id.startsWith('root/'))).toEqual(
    block(structure, 'root/dut/ddc1').children,
  )
  // The scope's own input and output are drawn as nodes of their own.
  expect(inside.nodes).toHaveLength(block(structure, 'root/dut/ddc1').children.length + 2)
})

test('the reader can pan, zoom and fit, and cannot move, connect or delete anything', async ({ page }) => {
  const structure = await open(page, 'ddc')
  const start = await settled(page, structure)
  const frame = page.frameLocator('iframe')
  const at = (drawn: Drawn, id: string) => drawn.nodes.find((node) => node.id === id)!
  const center = (area: Box) => ({ x: area.x + area.width / 2, y: area.y + area.height / 2 })
  const drag = async (from: Point, to: Point) => {
    await page.mouse.move(from.x, from.y)
    await page.mouse.down()
    await page.mouse.move((from.x + to.x) / 2, (from.y + to.y) / 2, { steps: 4 })
    await page.mouse.move(to.x, to.y, { steps: 4 })
    await page.mouse.up()
  }
  const current = () => read(page.frames().at(-1)!)
  const offsets = (drawn: Drawn) => drawn.nodes.map((node) => [node.x - drawn.nodes[0]!.x, node.y - drawn.nodes[0]!.y])

  // Dragging the empty canvas moves every block together.
  await drag({ x: 60, y: 60 }, { x: 140, y: 110 })
  const panned = await current()
  expect(at(panned, 'root/stim').x - at(start, 'root/stim').x).toBeCloseTo(80, 0)
  expect(at(panned, 'root/check').y - at(start, 'root/check').y).toBeCloseTo(50, 0)

  // Dragging a block does not move it among the others.
  const stim = at(panned, 'root/stim')
  await drag({ x: stim.x + 20, y: stim.y + 12 }, { x: stim.x + 90, y: stim.y + 70 })
  expect(offsets(await current())).toEqual(offsets(panned))

  // Dragging from an output to an input makes no connection.
  const output = panned.ports.find((port) => port.node === 'root/scope_in' && port.port === 'psd')!
  const input = panned.ports.find((port) => port.node === 'root/check' && port.port === 'psd0')!
  await drag(output, input)
  // Delete and Backspace remove nothing.
  await page.mouse.click(center(at(panned, 'root/dut')).x, center(at(panned, 'root/dut')).y)
  await page.keyboard.press('Delete')
  await page.keyboard.press('Backspace')
  const kept = await current()
  expect(kept.nodes).toHaveLength(start.nodes.length)
  expect(kept.wires).toHaveLength(start.wires.length)
  expect(offsets(kept)).toEqual(offsets(panned))

  // The wheel zooms.
  const before = await current()
  await page.mouse.move(center(at(before, 'root/dut')).x, center(at(before, 'root/dut')).y)
  await page.mouse.wheel(0, -240)
  await expect(async () => {
    expect(at(await current(), 'root/dut').width).toBeGreaterThan(at(before, 'root/dut').width * 1.1)
  }).toPass()

  // Once the reader has chosen a view, a resize leaves it alone.
  const zoomed = await current()
  await page.evaluate(() => window.harness.resize(700, 420))
  await page.waitForTimeout(250)
  expect(at(await current(), 'root/dut').width).toBeCloseTo(at(zoomed, 'root/dut').width, 1)

  // The zoom buttons count as the reader's choice as well.
  await frame.getByRole('button', { name: /fit view/i }).click()
  await settled(page, structure)
  await frame.getByRole('button', { name: /zoom out/i }).click()
  await expect(async () => {
    expect(at(await current(), 'root/dut').width).toBeLessThan(at(zoomed, 'root/dut').width)
  }).toPass()
  const shrunk = await settled(page, structure)
  await page.evaluate(() => window.harness.resize(900, 520))
  await page.waitForTimeout(250)
  expect(at(await current(), 'root/dut').width).toBeCloseTo(at(shrunk, 'root/dut').width, 1)

  // Fit shows everything again, and resizing follows once more.
  await frame.getByRole('button', { name: /fit view/i }).click()
  expectRootDrawn(await settled(page, structure), structure)
  await page.evaluate(() => window.harness.resize(520, 360))
  await expect(async () => {
    const fitted = await settled(page, structure)
    expect(fitted.viewport.width).toBe(520)
  }).toPass()
})
