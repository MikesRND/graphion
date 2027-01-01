// Select blocks, ports and wires in the launched page and in a foreign frame, and
// compare what the inspector shows with the exported document.
import { expect, test, type CDPSession, type Frame, type Locator, type Page } from '@playwright/test'
import { inspect, type Inspection } from '../../src/core/inspection'
import { readStructure, type StructureDocument } from '../../src/core/structure'
import type { Selection } from '../../src/core/workspace'
import { loadFixture } from '../fixtures'
import { TOPOLOGIES, workbenchUrl } from './launchers'

const HARNESS = `http://127.0.0.1:${process.env.HARNESS_PORT}/tests/browser/harness.html`
const url = workbenchUrl('ddc')

type Surface = Page | Frame
const inspector = (page: Page) => page.getByRole('complementary', { name: 'Inspector' })
const subtitle = (page: Page) => inspector(page).locator('header p')
const body = (surface: Surface, name: string) =>
  surface.locator('.wb-diagram').getByRole('button', { name: `Inspect ${name}`, exact: true })
const node = (surface: Surface, path: string) => surface.locator(`[data-node="${path}"]`)
/** A port wherever it is drawn: on its block, or at the edge of its block's own diagram. */
const port = (surface: Surface, path: string, name: string) =>
  surface.getByRole('button', { name: `Inspect port ${path}.${name}`, exact: true })
// Aim at the actual title, even when a composite's controls are scaled down.
async function pressTitle(button: Locator, touch = false) {
  const box = (await button.boundingBox())!
  const at = await centre(button.locator('..').locator('.wb-title'))
  const position = { x: at.x - box.x, y: at.y - box.y }
  if (touch) await button.tap({ position })
  else await button.click({ position })
}
const enter = (page: Page, name: string) => page.getByRole('main').getByRole('link', { name: `Open ${name}` })
const viewport = (surface: Surface) => surface.locator('.react-flow__viewport').evaluate((view) => view.style.transform)
const scope = (page: Page) => page.locator('[data-scope]')
const centre = async (locator: Locator) => {
  const { x, y, width, height } = (await locator.boundingBox())!
  return { x: x + width / 2, y: y + height / 2 }
}

/**
 * The library withholds the click that ends a drag with a listener it removes on the
 * next turn of the timers. A press sent sooner than any hand could send it would be
 * withheld too, so wait for that turn.
 */
const settled = (surface: Surface) => surface.evaluate(() => new Promise((turn) => setTimeout(turn, 0)))

/** The classes of the element under a point of the page. */
const under = (page: Page, { x, y }: { x: number; y: number }) =>
  page.evaluate(([x, y]) => document.elementFromPoint(x!, y!)?.getAttribute('class') ?? '', [x, y])

/** A point of a wire's route where a press reaches that wire and nothing drawn over it. */
function onWire(surface: Surface, id: string): Promise<{ x: number; y: number }> {
  return surface.evaluate((id) => {
    const route = document.querySelector<SVGPathElement>(`path[data-wire="${id}"]`)!
    const toScreen = route.getScreenCTM()!
    const length = route.getTotalLength()
    for (let along = length / 2; along < length; along += 3) {
      const { x, y } = route.getPointAtLength(along).matrixTransform(toScreen)
      if (document.elementFromPoint(x, y)?.closest(`[data-hit="${id}"]`)) return { x, y }
    }
    throw new Error(`No point of ${id} can be pressed`)
  }, id)
}

interface Shown {
  title: string
  subtitle: string
  open: string | null
  groups: { title: string; facts: { label: string; value: string; note: string | null; linked: boolean }[] }[]
}

/** Everything the inspector shows, read from the page. */
function shown(page: Page): Promise<Shown> {
  return inspector(page).evaluate((panel) => ({
    title: panel.querySelector('h2')!.textContent,
    subtitle: panel.querySelector('header p')!.textContent,
    open: panel.querySelector('a')?.getAttribute('href') ?? null,
    groups: [...panel.querySelectorAll('.wb-facts')].map((section) => ({
      title: section.querySelector('h3')!.textContent,
      facts: [...section.querySelectorAll('.wb-fact')].map((row) => ({
        label: row.querySelector('dt')!.textContent,
        value: row.querySelector('.wb-fact-value')!.textContent,
        note: row.querySelector('small')?.textContent ?? null,
        linked: row.querySelector('button') !== null,
      })),
    })),
  }))
}

/** What the inspector should show for the core's reading of a selection. */
function expected(structure: StructureDocument, selection: Selection): Shown {
  const inspection = inspect(structure, selection) as Inspection
  return {
    title: inspection.title,
    subtitle: inspection.subtitle,
    open: inspection.composite && '#' + inspection.composite,
    groups: inspection.groups.map(({ title, facts }) => ({
      title,
      facts: facts.map((row) => ({
        label: row.label,
        value: row.value,
        note: row.note ?? null,
        linked: row.select !== undefined,
      })),
    })),
  }
}

const value = (view: Shown, group: string, label: string) =>
  view.groups.find(({ title }) => title === group)?.facts.find((row) => row.label === label)?.value

let problems: string[]
test.beforeEach(({ page }) => {
  problems = []
  page.on('pageerror', (error) => problems.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') problems.push(message.text())
  })
})
test.afterEach(() => {
  expect(problems).toEqual([])
})

// One block, one port and one wire of each topology, each with something of its own to show.
const CASES = {
  'time-domain': { block: 'root/filter', port: ['root/tone', 'y'], wire: ['root/filter', 'root/scope_out'] },
  ddc: { block: 'root/dut', port: ['root/dut', 'bands'], wire: ['root/dut', 'root/scope1'] },
  'ber-bpsk': { block: 'root/chan', port: ['root/counter', 'ref'], wire: ['root/delay', 'root/counter'] },
  'ber-qpsk-viewer': { block: 'root/viewer', port: ['root/viewer', 'points'], wire: ['root/rx', 'root/viewer'] },
} as const satisfies Record<(typeof TOPOLOGIES)[number], unknown>

for (const name of TOPOLOGIES) {
  test(`${name}: the facts shown for a block, a port and a wire are the document's`, async ({ page }) => {
    const structure = readStructure(loadFixture(name))
    const { blocks, connections } = structure.description
    const find = (path: string) => blocks.find((record) => record.path === path)!
    const chosen = CASES[name]
    await page.goto(workbenchUrl(name))
    await expect(scope(page)).toHaveAttribute('data-scope', 'root')
    await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')

    const block = find(chosen.block)
    await pressTitle(body(page, block.path.split('/').at(-1)!))
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText(block.path.split('/').at(-1)!)
    let view = await shown(page)
    expect(view).toEqual(expected(structure, { kind: 'block', path: block.path }))
    expect(view.subtitle).toBe(block.definition.qualname)
    expect(value(view, 'Block', 'Path')).toBe(block.path)
    expect(value(view, 'Block', 'Definition')).toBe(`${block.definition.module}.${block.definition.qualname}`)
    expect(value(view, 'Context', 'n')).toBe(String(block.context!.n))
    expect(value(view, 'Context', 'channels')).toBe(String(block.context!.channels))
    expect(value(view, 'Context', 'dtype')).toBe(block.context!.dtype)
    const declared = (kind: string) =>
      block.declarations.filter((declaration) => declaration.kind === kind).map((declaration) => declaration.name)
    for (const [title, kind] of Object.entries({
      Params: 'Param',
      Controls: 'Control',
      Inputs: 'In',
      Outputs: 'Out',
      State: 'State',
    })) {
      const rows = view.groups.find((group) => group.title === title)?.facts ?? []
      expect(rows.map((row) => row.label)).toEqual(declared(kind))
      if (kind === 'In' || kind === 'Out') {
        expect(rows.map((row) => row.note)).toEqual(declared(kind).map((port) => block.storage![port]))
      }
    }

    const [path, portName] = chosen.port
    const owner = find(path)
    const declaration = owner.declarations.find((candidate) => candidate.name === portName)!
    await port(page, path, portName).click()
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText(portName)
    view = await shown(page)
    expect(view).toEqual(expected(structure, { kind: 'port', path, port: portName }))
    expect(value(view, 'Port', 'Block')).toBe(path)
    expect(value(view, 'Port', 'Direction')).toBe(declaration.kind === 'In' ? 'Input' : 'Output')
    expect(value(view, 'Port', 'Dtype')).toBe((declaration.dtype as { value: string }).value)
    const sizes = declaration.shape!.map((size) => (size as { value: number }).value)
    expect(value(view, 'Port', 'Shape')).toBe(`(${sizes.join(', ')}${sizes.length === 1 ? ',' : ''})`)
    expect(value(view, 'Port', 'Storage')).toBe(owner.storage![portName])
    const rate = structure.rates.ports[path]?.[portName]
    expect(value(view, 'Port', 'Rate')).toBe(rate && `${rate.rate_exact!.numerator.toLocaleString('en-US')} Hz`)

    const [from, to] = chosen.wire
    const index = connections.findIndex(({ source, destination }) => source.path === from && destination.path === to)
    const connection = connections[index]!
    const at = await onWire(page, `wire-${index}`)
    await page.mouse.click(at.x, at.y)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toContainText('→')
    view = await shown(page)
    expect(view).toEqual(expected(structure, { kind: 'wire', id: `wire-${index}` }))
    expect(value(view, 'Connection', 'Owner')).toBe(connection.owner)
    expect(value(view, 'Connection', 'Source')).toBe(`${connection.source.path}.${connection.source.port}`)
    expect(value(view, 'Connection', 'Destination')).toBe(
      `${connection.destination.path}.${connection.destination.port}`,
    )
    const range = (channels: typeof connection.source.channels) =>
      channels
        ? `[${(channels.start as { value: number }).value}:${(channels.stop as { value: number }).value}]`
        : 'all'
    expect(value(view, 'Connection', 'Source channels')).toBe(range(connection.source.channels))
    expect(value(view, 'Connection', 'Destination channels')).toBe(range(connection.destination.channels))
    await expect(page.locator('.wb-wire.wb-selected path[data-wire]')).toHaveAttribute('data-wire', `wire-${index}`)
  })
}

test('a press on a block selects it without opening it, and both ways in leave the selection alone', async ({
  page,
}) => {
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  await pressTitle(body(page, 'dut'))
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  await expect(node(page, 'root/dut')).toContainClass('wb-selected')
  await expect(page.locator('.wb-selected')).toHaveCount(1)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut')
  await expect(page).toHaveURL(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')

  // The inspector offers the same way in as the block's own control.
  await inspector(page).getByRole('link', { name: 'Open dut' }).click()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(page).toHaveURL(url + '#root/dut')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut')
  // The selected block is not drawn inside itself, and nothing else is marked for it.
  await expect(page.locator('.wb-selected')).toHaveCount(0)
  // It is already open, so there is no further way in to offer.
  await expect(inspector(page).getByRole('link')).toHaveCount(0)
  await page.goBack()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  await expect(inspector(page).getByRole('link', { name: 'Open dut' })).toBeVisible()

  await pressTitle(body(page, 'stim'))
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await expect(inspector(page).getByRole('link')).toHaveCount(0)
  await enter(page, 'dut').click()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await page.reload()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
})

for (const kind of ['block', 'port', 'wire']) {
  test(`a hidden ${kind} marks its nearest visible composite without selecting it`, async ({ page }) => {
    const branch = 'root/dut/ddc1'
    await page.goto(url + '#' + branch)
    await expect(scope(page)).toHaveAttribute('data-scope', branch)
    if (kind === 'block') await pressTitle(body(page, 'fir'))
    else if (kind === 'port') await port(page, branch + '/fir', 'y').click()
    else {
      const id = await page.locator('path[data-wire]').first().getAttribute('data-wire')
      const point = await onWire(page, id!)
      await page.mouse.click(point.x, point.y)
    }
    const panel = inspector(page).locator('.wb-inspector')
    await expect(panel).toHaveAttribute('data-kind', kind)
    const original = await shown(page)
    const mark = page.locator('.wb-contains-selection')
    const up = (name: string) => page.getByRole('navigation').getByRole('link', { name, exact: true }).click()
    await up('dut')
    await expect(mark).toHaveAttribute('data-node', branch)
    await expect(mark).toHaveCSS('outline-style', 'dashed')
    await expect(body(page, 'ddc1')).toHaveAccessibleDescription('Contains the selection')
    await expect(body(page, 'ddc1')).toHaveAttribute('aria-current', 'false')
    expect(await shown(page)).toEqual(original)
    await up('root')
    await expect(mark).toHaveAttribute('data-node', 'root/dut')
    expect(await shown(page)).toEqual(original)
    await enter(page, 'dut').click()
    await enter(page, 'ddc0').click()
    await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut/ddc0')
    await expect(mark).toHaveCount(0)
    expect(await shown(page)).toEqual(original)
    await page.goBack()
    await expect(mark).toHaveAttribute('data-node', branch)
    await enter(page, 'ddc1').click()
    await expect(scope(page)).toHaveAttribute('data-scope', branch)
    await expect(mark).toHaveCount(0)
    await expect(page.locator('.wb-selected')).toHaveCount(1)
    expect(await shown(page)).toEqual(original)
    await up('root')
    await expect(mark).toHaveCount(1)
    await page.keyboard.press('Escape')
    await expect(mark).toHaveCount(0)
  })
}

test("a port is one item on its block and at the edge of its block's own diagram", async ({ page }) => {
  await page.goto(url)
  await port(page, 'root/dut', 'bands').click()
  await expect(port(page, 'root/dut', 'bands')).toHaveAttribute('aria-current', 'true')
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'false')
  await expect(subtitle(page)).toHaveText('Output of dut')
  await enter(page, 'dut').click()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  const edge = page.locator('[data-kind="output"]')
  await expect(edge).toContainClass('wb-selected')
  await expect(edge.getByRole('button')).toHaveAccessibleName('Inspect port root/dut.bands')
  await expect(port(page, 'root/dut', 'bands')).toHaveAttribute('aria-current', 'true')
  await expect(page.locator('.wb-assembly')).toHaveAttribute('aria-current', 'true')
  await expect(page.locator('.wb-selected')).toHaveCount(2)

  // The other edge is the same block's input, selected from here.
  await page.locator('[data-kind="input"]').getByRole('button').click()
  await expect(subtitle(page)).toHaveText('Input of dut')
  await expect(edge).not.toContainClass('wb-selected')
  await expect(page.locator('.wb-assembly')).toHaveAttribute('aria-current', 'false')
  await page.goBack()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  await expect(port(page, 'root/dut', 'x')).toHaveAttribute('aria-current', 'true')
  await expect(port(page, 'root/scope_in', 'x')).toHaveAttribute('aria-current', 'false')
})

test("a wire's label selects it too, and a wire that is not drawn stays selected", async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  const index = structure.description.connections.findIndex(
    ({ source, destination }) => source.path === 'root/dut' && destination.path === 'root/scope2',
  )
  await page.goto(url)
  const label = await centre(page.locator(`[data-label="wire-${index}"]`))
  await page.mouse.click(label.x, label.y)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut.bands → scope2.x')
  await expect(page.locator('.wb-wire.wb-selected')).toHaveCount(1)
  await expect(page.locator('.wb-wire.wb-selected [data-label]')).toHaveText('[4:6]')
  // Three wires leave `bands` along one stretch. The selected one must be the one on top there.
  const stacking = () =>
    page.evaluate(() =>
      [...document.querySelectorAll('path[data-source-port="bands"]')].map((route) => ({
        selected: route.closest('.wb-wire')!.classList.contains('wb-selected'),
        level: Number(getComputedStyle(route.closest('svg')!).zIndex),
      })),
    )
  const above = (wires: Awaited<ReturnType<typeof stacking>>) => {
    const top = wires.find((wire) => wire.selected)!.level
    return wires.filter((wire) => !wire.selected).every((wire) => wire.level < top)
  }
  expect(await stacking()).toHaveLength(3)
  expect(above(await stacking())).toBe(true)
  // The first of the three is drawn first, under the other two, until it is selected.
  const first = await centre(page.locator('[data-label]').first())
  await page.mouse.click(first.x, first.y)
  await expect(page.locator('.wb-wire.wb-selected [data-label]')).toHaveText('[0:2]')
  expect(above(await stacking())).toBe(true)
  await page.mouse.click(label.x, label.y)
  await expect(page.locator('.wb-wire.wb-selected [data-label]')).toHaveText('[4:6]')
  await enter(page, 'dut').click()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(page.locator('.wb-wire.wb-selected')).toHaveCount(0)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut.bands → scope2.x')
})

test('selecting leaves the pan and zoom the reader chose, and a fitted diagram stays fitted', async ({ page }) => {
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  const fitted = await viewport(page)
  const width = () => page.getByRole('main').evaluate((main) => main.clientWidth)
  const before = await width()
  await pressTitle(body(page, 'dut'))
  await port(page, 'root/check', 'psd1').click()
  await page.keyboard.press('Escape')
  expect(await viewport(page)).toBe(fitted)
  expect(await width()).toBe(before)
  // Still following the window, as a diagram nobody has moved does.
  await page.setViewportSize({ width: 1100, height: 700 })
  await expect.poll(() => viewport(page)).not.toBe(fitted)
  for (const drawn of await page.locator('[data-node]').all()) await expect(drawn).toBeInViewport({ ratio: 0.99 })

  await page.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(() => viewport(page)).toContain('scale(1.')
  await page.mouse.move(40, 120)
  await page.mouse.down()
  await page.mouse.move(100, 170, { steps: 4 })
  await page.mouse.up()
  const chosen = await viewport(page)
  await settled(page)
  await pressTitle(body(page, 'scope0'))
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('scope0')
  await port(page, 'root/scope0', 'psd').click()
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('psd')
  const at = await onWire(page, 'wire-0')
  await page.mouse.click(at.x, at.y)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim.y → dut.x')
  await inspector(page).getByRole('button', { name: 'Clear the selection' }).click()
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
  expect(await viewport(page)).toBe(chosen)
})

test('a drag that starts on a block, a port, a wire or its label pans and selects nothing', async ({ page }) => {
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  const title = async (name: string) => {
    return centre(body(page, name).locator('..').locator('.wb-title'))
  }
  const starts = [
    () => title('scope1'),
    () => centre(port(page, 'root/check', 'psd1')),
    () => onWire(page, 'wire-0'),
    () => centre(page.locator('[data-label]').first()),
  ]
  for (const start of starts) {
    const from = await start()
    const before = await viewport(page)
    await page.mouse.move(from.x, from.y)
    await page.mouse.down()
    await page.mouse.move(from.x + 24, from.y + 18, { steps: 6 })
    await page.mouse.up()
    await expect.poll(() => viewport(page)).not.toBe(before)
    await expect(page.locator('.wb-selected')).toHaveCount(0)
    await settled(page)
  }
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
  // The same press without the drag selects.
  const press = await starts[0]!()
  await page.mouse.click(press.x, press.y)
  await expect(body(page, 'scope1')).toHaveAttribute('aria-current', 'true')
})

test('a press on the empty canvas lets go of the selection, and a drag across it does not', async ({ page }) => {
  await page.goto(url)
  await pressTitle(body(page, 'check'))
  await expect(body(page, 'check')).toHaveAttribute('aria-current', 'true')
  const before = await viewport(page)
  await page.mouse.move(60, 150)
  await page.mouse.down()
  await page.mouse.move(90, 170, { steps: 4 })
  await page.mouse.up()
  await expect.poll(() => viewport(page)).not.toBe(before)
  await expect(body(page, 'check')).toHaveAttribute('aria-current', 'true')
  await settled(page)
  await page.mouse.click(60, 150)
  await expect(body(page, 'check')).toHaveAttribute('aria-current', 'false')
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
})

test('the keyboard selects a block, then reaches its ports and their connections in the inspector', async ({
  page,
}) => {
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  // Ports are not tab stops in the diagram. A block's body comes before its way in.
  await body(page, 'stim').focus()
  await page.keyboard.press('Tab')
  await expect(body(page, 'dut')).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('main').getByRole('button', { name: 'Expand dut' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(enter(page, 'dut')).toBeFocused()
  await page.keyboard.press('Shift+Tab')
  await page.keyboard.press('Shift+Tab')
  await page.keyboard.press('Enter')
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut')
  await expect(body(page, 'dut')).toBeFocused()
  await page.keyboard.press('Tab')
  await page.keyboard.press('Tab')
  await page.keyboard.press('Tab')
  await expect(body(page, 'scope_in')).toBeFocused()
  await page.keyboard.press('Space')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('scope_in')

  const row = inspector(page).getByRole('region', { name: 'Inputs' }).getByRole('button', { name: 'x <f8 (2, 4096)' })
  await expect(row).toHaveAttribute('title', 'Inspect port root/scope_in.x')
  await row.focus()
  await page.keyboard.press('Enter')
  await expect(subtitle(page)).toHaveText('Input of scope_in')
  await expect(port(page, 'root/scope_in', 'x')).toHaveAttribute('aria-current', 'true')
  // The pressed row is gone. Focus moves to the new title and not back to the top of the page.
  await expect(inspector(page).getByRole('heading', { level: 2 })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(inspector(page).getByRole('button', { name: 'Clear the selection' })).toBeFocused()
  await inspector(page).getByRole('button', { name: 'From root/stim.y', exact: true }).press('Enter')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim.y → scope_in.x')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toBeFocused()
  await expect(page.locator('.wb-wire.wb-selected')).toHaveCount(1)
  // A wire also gives a route to the block that owns it.
  await inspector(page).getByRole('button', { name: 'Owner root', exact: true }).press('Enter')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('root')
  await expect(subtitle(page)).toHaveText('Testbench')
  // Each selection is also spoken, from a region that was there before the first one.
  await expect(inspector(page).locator('[aria-live="polite"]')).toHaveText('root, Testbench')
  await inspector(page).getByRole('button', { name: 'Clear the selection' }).press('Enter')
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
  await expect(inspector(page).locator('[aria-live="polite"]')).toHaveText('')
  await expect(page.getByRole('navigation').getByRole('button', { name: 'Inspect root' })).toBeFocused()
  // A selection made in the diagram leaves focus on the block that was pressed.
  await body(page, 'stim').focus()
  await page.keyboard.press('Enter')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await expect(body(page, 'stim')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
  await expect(body(page, 'stim')).toBeFocused()
})

test('unresolved facts show on the block, the port and the wire they apply to', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  structure.description.unresolved = [
    { path: 'root', declaration: null, fact: 'channels', reason: 'Bounds await setup.' },
    { path: 'root/dut', declaration: 'freqs', fact: 'value_type', reason: 'The annotation is opaque.' },
    { path: 'root/dut', declaration: 'bands', fact: 'shape', reason: 'N is not known yet.' },
  ]
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  const open = inspector(page).getByRole('region', { name: 'Unresolved' })
  await pressTitle(body(page, 'dut'))
  await expect(open.locator('.wb-fact')).toHaveText([
    'value_type of freqs' + 'The annotation is opaque.',
    'shape of bands' + 'N is not known yet.',
  ])
  await port(page, 'root/dut', 'bands').click()
  await expect(open.locator('.wb-fact')).toHaveText(['shape of bands' + 'N is not known yet.'])
  await port(page, 'root/dut', 'x').click()
  await expect(subtitle(page)).toHaveText('Input of dut')
  await expect(open).toHaveCount(0)
  const at = await onWire(page, 'wire-0')
  await page.mouse.click(at.x, at.y)
  await expect(open.locator('.wb-fact')).toHaveText(['channels' + 'Bounds await setup.'])
  await pressTitle(body(page, 'stim'))
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await expect(open).toHaveCount(0)
})

test('recover from an unreadable item at the root by keyboard or pointer, in the same snapshot', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  const dut = structure.description.blocks.find((record) => record.path === 'root/dut')!
  Object.assign(dut.storage!, { bands: { invalid: true } })
  let reads = 0
  await page.route('**/structure.json', (route) => {
    reads++
    return route.fulfill({ json: structure })
  })
  await page.goto(url)
  await pressTitle(body(page, 'stim'))
  const current = page.getByRole('navigation').getByRole('button')
  const back = page.getByRole('button', { name: 'Back to diagram' })
  for (const keyboard of [true, false]) {
    await port(page, 'root/dut', 'bands').click()
    await expect(page.getByRole('alert')).toContainText('cannot be read')
    await expect(current).toBeFocused()
    await page.keyboard.press('Escape')
    if (keyboard) {
      await page.keyboard.press('Tab')
      await expect(back).toBeFocused()
      await page.keyboard.press('Enter')
    } else await back.click()
    await expect(current).toBeFocused()
    await expect(current).toBeEnabled()
    await expect(page.getByRole('alert')).toBeHidden()
    await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
    await expect(inspector(page).locator('h2')).toHaveText('stim')
    await expect(page).toHaveURL(url)
  }
  expect(reads).toBe(1)
  await current.click()
  await expect(inspector(page).locator('h2')).toHaveText('root')
})

test('a record that cannot be read is reported, and the selection stays as it was', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  const dut = structure.description.blocks.find((record) => record.path === 'root/dut')!
  // Cast to a shape: no list of sizes holds null, and the document's own checks do not look this deep.
  dut.declarations.find((declaration) => declaration.name === 'bands')!.shape = [null] as unknown as []
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  await pressTitle(body(page, 'stim'))
  await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  await pressTitle(body(page, 'dut'))
  await expect(page.getByRole('alert')).toContainText("The description's record of the selected item cannot be read.")
  await expect(page.getByRole('main')).toBeHidden()
  // Opening a scope brings the views back.
  await page.goto(url + '#root/dut')
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await page.goBack()
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  // What was selected before the unreadable record still is.
  await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'false')
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
})

test('a standalone leaf is selected like any block and has no way in', async ({ page }) => {
  const structure = readStructure(loadFixture('time-domain'))
  const tone = structure.description.blocks.find((record) => record.path === 'root/tone')!
  structure.description.blocks = [{ ...tone, path: 'root' }]
  structure.description.connections = []
  structure.rates.ports = { root: structure.rates.ports['root/tone']! }
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(workbenchUrl('time-domain'))
  await pressTitle(body(page, 'root'))
  expect(await shown(page)).toEqual(expected(structure, { kind: 'block', path: 'root' }))
  await expect(inspector(page).getByRole('link')).toHaveCount(0)
  await port(page, 'root', 'y').click()
  expect(await shown(page)).toEqual(expected(structure, { kind: 'port', path: 'root', port: 'y' }))
  await expect(subtitle(page)).toHaveText('Output of root')
})

test('in a narrow window the inspector takes the foot of the page only while something is selected', async ({
  page,
}) => {
  await page.setViewportSize({ width: 412, height: 839 })
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  await expect(inspector(page)).toBeHidden()
  const height = () => page.getByRole('main').evaluate((main) => main.clientHeight)
  const whole = await height()
  await pressTitle(body(page, 'dut'))
  await expect(inspector(page)).toBeVisible()
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut')
  const panel = (await inspector(page).boundingBox())!
  expect(panel.y + panel.height).toBeCloseTo(839, 0)
  expect(panel.height).toBeLessThanOrEqual(whole * 0.45 + 1)
  expect(await height()).toBeLessThan(whole)
  // The diagram keeps to the room that is left and shows all of the scope in it.
  for (const drawn of await page.locator('[data-node]').all()) await expect(drawn).toBeInViewport({ ratio: 0.99 })
  const main = (await page.getByRole('main').boundingBox())!
  expect(main.y + main.height).toBeLessThanOrEqual(panel.y)
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  await inspector(page).getByRole('button', { name: 'Clear the selection' }).click()
  await expect(inspector(page)).toBeHidden()
  expect(await height()).toBe(whole)
})

test('a double click selects once, wherever the second click falls', async ({ page }) => {
  // In a narrow window the first click moves the diagram, so the second meets something else.
  await page.setViewportSize({ width: 412, height: 839 })
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  const at = await centre(body(page, 'stim'))
  const fitted = await viewport(page)
  await page.mouse.click(at.x, at.y)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await expect.poll(() => viewport(page)).not.toBe(fitted)
  expect(await under(page, at)).toContain('react-flow__pane')
  await page.mouse.down({ clickCount: 2 })
  await page.mouse.up({ clickCount: 2 })
  // Long enough for a second click that did count to have cleared the selection.
  await page.waitForTimeout(300)
  await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
  await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  // A click of its own, later, does clear it.
  await page.mouse.click(at.x, at.y)
  await expect(inspector(page)).toBeHidden()
})

test.describe('by touch', () => {
  test.use({ hasTouch: true })

  async function tap(session: CDPSession, { x, y }: { x: number; y: number }, seconds: number) {
    await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }], timestamp: seconds })
    await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [], timestamp: seconds + 0.03 })
  }

  test('a tap selects a block, a port and a wire, a drag from a block pans, and a tap on the canvas clears', async ({
    page,
  }) => {
    const session = await page.context().newCDPSession(page)
    await page.goto(url)
    await expect(scope(page)).toHaveAttribute('data-scope', 'root')
    await pressTitle(body(page, 'dut'), true)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('dut')
    await port(page, 'root/dut', 'bands').tap()
    await expect(subtitle(page)).toHaveText('Output of dut')
    const wire = await onWire(page, 'wire-0')
    await page.touchscreen.tap(wire.x, wire.y)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim.y → dut.x')

    const from = await centre(node(page, 'root/scope1').locator('.wb-title'))
    const before = await viewport(page)
    const touch = (type: 'touchStart' | 'touchMove' | 'touchEnd', points: { x: number; y: number }[]) =>
      session.send('Input.dispatchTouchEvent', { type, touchPoints: points })
    await touch('touchStart', [from])
    for (let step = 1; step <= 6; step++) await touch('touchMove', [{ x: from.x + 8 * step, y: from.y + 10 * step }])
    await touch('touchEnd', [])
    await expect.poll(() => viewport(page)).not.toBe(before)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim.y → dut.x')

    // The inspector's way in does not depend on how small the block is drawn.
    await pressTitle(body(page, 'dut'), true)
    await inspector(page).getByRole('link', { name: 'Open dut' }).tap()
    await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
    await page.goBack()
    await expect(scope(page)).toHaveAttribute('data-scope', 'root')
    await page.touchscreen.tap(30, 150)
    await expect(inspector(page)).toHaveText('Select a block, a port or a wire to see its facts.')
  })

  // Record what Chrome actually sent. A missing second tap must not pass as an ignored one.
  async function doubleTap(page: Page, at: { x: number; y: number }, target: Locator) {
    const session = await page.context().newCDPSession(page)
    const now = Date.now() / 1000
    await tap(session, at, now)
    await expect(target).toBeVisible()
    await expect
      .poll(() => target.evaluate((element, { x, y }) => element.contains(document.elementFromPoint(x, y)), at))
      .toBe(true)
    await target.evaluate((element) => {
      document.addEventListener(
        'click',
        (event) => {
          if (event.target instanceof Node && element.contains(event.target)) {
            document.body.dataset.tapCount = String(event.detail)
          }
        },
        { capture: true, once: true },
      )
    })
    await tap(session, at, now + 0.15)
    await expect(page.locator('body')).toHaveAttribute('data-tap-count', '2')
    await settled(page)
  }

  for (const [name, x, y, action] of [
    ['dut', 43, 562, 'Open'],
    ['check', 388, 506, 'Clear'],
  ] as const) {
    test(`a double tap on a block ignores the inspector's ${action} under the second tap`, async ({ page }) => {
      await page.setViewportSize({ width: 412, height: 839 })
      await page.goto(url)
      // Place the title where the inspector control will appear on the first tap.
      const box = (await body(page, name).boundingBox())!
      await page.mouse.move(210, 160)
      await page.mouse.down()
      await page.mouse.move(210 + x - box.x - box.width / 3, 160 + y - box.y - box.height / 7, { steps: 6 })
      await page.mouse.up()
      await settled(page)
      const target = inspector(page).locator(action === 'Open' ? '.wb-inspector-open' : '.wb-inspector-close')
      await doubleTap(page, { x, y }, target)
      await expect(inspector(page).locator('h2')).toHaveText(name)
      await expect(page).toHaveURL(url)
    })
  }

  for (const action of ['Open', 'Source']) {
    test(`a double tap inside the inspector ignores the newly drawn ${action}`, async ({ page }) => {
      await page.setViewportSize({ width: 412, height: 839 })
      await page.goto(url)
      await port(page, 'root/dut', 'bands').click()
      await expect(subtitle(page)).toHaveText('Output of dut')
      const open = action === 'Open'
      const row = inspector(page).getByRole('button', { name: open ? 'Block root/dut' : 'To root/scope0.x' })
      const next = open
        ? inspector(page).getByRole('link', { name: 'Open dut' })
        : inspector(page).getByRole('button', { name: 'Source root/dut.bands' })
      // The trace affects the height of the panel. Measure where the next
      // action lands, then scroll the old row over that exact point.
      await row.press('Enter')
      const at = await centre(next)
      await port(page, 'root/dut', 'bands').press('Enter')
      const centreY = (await centre(row)).y
      await inspector(page).evaluate((element, amount) => {
        element.scrollTop = amount
      }, centreY - at.y)
      await doubleTap(page, at, next)
      await expect(inspector(page).locator('h2')).toHaveText(open ? 'dut' : 'dut.bands → scope0.x')
      await expect(page).toHaveURL(url)
    })
  }

  test('a double tap in a narrow window selects once', async ({ page }) => {
    await page.setViewportSize({ width: 412, height: 839 })
    const session = await page.context().newCDPSession(page)
    await page.goto(url)
    await expect(scope(page)).toHaveAttribute('data-scope', 'root')
    const at = await centre(body(page, 'stim'))
    const fitted = await viewport(page)
    const now = Date.now() / 1000
    await tap(session, at, now)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
    await expect.poll(() => viewport(page)).not.toBe(fitted)
    expect(await under(page, at)).toContain('react-flow__pane')
    await tap(session, at, now + 0.15)
    // Long enough for a second tap that did count to have cleared or replaced the selection.
    await page.waitForTimeout(300)
    await expect(inspector(page).getByRole('heading', { level: 2 })).toHaveText('stim')
    await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  })
})

test.describe('in a foreign frame', () => {
  const open = async (page: Page, mode?: 'inert') => {
    await page.goto(HARNESS)
    await page.evaluate(([structure, mode]) => window.harness.open(structure, undefined, mode), [
      loadFixture('ddc'),
      mode,
    ] as const)
    const frame = page.frames().find((candidate) => candidate.url().endsWith('frame.html'))!
    await expect(frame.locator('[data-node]')).toHaveCount(7)
    return frame
  }

  test('intents and selections cross as copies, and a selection moves nothing', async ({ page }) => {
    const frame = await open(page)
    await frame.getByRole('button', { name: /zoom in/i }).click()
    await expect.poll(() => viewport(frame)).toContain('scale(1.')
    await page.mouse.move(40, 60)
    await page.mouse.down()
    await page.mouse.move(90, 110, { steps: 4 })
    await page.mouse.up()
    const chosen = await viewport(frame)
    await settled(frame)

    await pressTitle(body(frame, 'dut'))
    await expect(body(frame, 'dut')).toHaveAttribute('aria-current', 'true')
    await port(frame, 'root/dut', 'bands').click()
    await expect(port(frame, 'root/dut', 'bands')).toHaveAttribute('aria-current', 'true')
    await expect(frame.locator('.wb-traced')).toHaveCount(0)
    await expect(body(frame, 'dut')).toHaveAttribute('aria-current', 'false')
    const at = await onWire(frame, 'wire-0')
    await page.mouse.click(at.x, at.y)
    await expect(frame.locator('.wb-wire.wb-selected path[data-wire]')).toHaveAttribute('data-wire', 'wire-0')
    await expect(port(frame, 'root/stim', 'y')).toContainClass('wb-traced')
    // Exactly the names, as plain values that survived a copy into the parent page.
    expect(await page.evaluate(() => window.harness.intents())).toEqual([
      { type: 'select', item: { kind: 'block', path: 'root/dut' } },
      { type: 'select', item: { kind: 'port', path: 'root/dut', port: 'bands' } },
      { type: 'select', item: { kind: 'wire', id: 'wire-0' } },
    ])
    expect(await page.evaluate(() => window.harness.selection())).toEqual({ kind: 'wire', id: 'wire-0' })
    expect(await viewport(frame)).toBe(chosen)

    // Another view of the same workspace selects. This one marks it and stays where it is.
    await page.evaluate(() => window.harness.select({ kind: 'block', path: 'root/check' }))
    await expect(body(frame, 'check')).toHaveAttribute('aria-current', 'true')
    await expect(frame.locator('.wb-selected')).toHaveCount(1)
    await page.evaluate(() => window.harness.select({ kind: 'block', path: 'root/dut/ddc1/fir' }))
    await expect(frame.locator('.wb-selected')).toHaveCount(0)
    await expect(node(frame, 'root/dut')).toContainClass('wb-contains-selection')
    expect(await viewport(frame)).toBe(chosen)

    // Rebuilt in another frame from copies, the view marks the same selection.
    await page.evaluate(() => window.harness.select({ kind: 'port', path: 'root/stim', port: 'y' }))
    await expect(frame.locator('.wb-contains-selection')).toHaveCount(0)
    expect(await page.evaluate(() => window.harness.rebuild())).toBe(0)
    const rebuilt = page
      .frames()
      .find((candidate) => candidate.url().endsWith('frame.html') && !candidate.isDetached())!
    await expect(port(rebuilt, 'root/stim', 'y')).toHaveAttribute('aria-current', 'true')
    await rebuilt.locator('.react-flow__pane').click({ position: { x: 30, y: 30 } })
    await expect(rebuilt.locator('.wb-selected')).toHaveCount(0)
    expect(await page.evaluate(() => window.harness.selection())).toBeNull()
  })

  test('a diagram that is given no way to send only shows its drawing', async ({ page }) => {
    const frame = await open(page, 'inert')
    await expect(frame.getByRole('button', { name: /Inspect/ })).toHaveCount(0)
    await expect(frame.locator('[data-hit]')).toHaveCount(0)
    await expect(frame.locator('span.wb-port-name')).toHaveCount(15)
    await expect(frame.getByRole('link')).toHaveCount(1) // React Flow's attribution
    await page.evaluate(() => window.harness.select({ kind: 'block', path: 'root/dut' }))
    await expect(node(frame, 'root/dut')).toContainClass('wb-selected')
    await frame.locator('[data-node="root/dut"]').click({ force: true })
    expect(await page.evaluate(() => window.harness.intents())).toHaveLength(1)
  })
})

test('the highlighted wire takes the click on a shared stretch, including after changing wires', async ({ page }) => {
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  const route = (name: string) => page.locator(`path[data-source-port="bands"][data-destination-node="root/${name}"]`)
  // React Flow mounts the paths and their separate hit areas after the scope appears.
  for (const name of ['scope1', 'scope2']) {
    const id = await route(name).getAttribute('data-wire')
    await expect(page.locator(`[data-hit="${id}"] path`)).toBeAttached()
  }
  // Find the middle of a shared stretch, away from the port target and the branch.
  const at = await page.evaluate(() => {
    const paths = [...document.querySelectorAll<SVGPathElement>('path[data-source-port="bands"]')]
    const one = paths.find((path) => path.dataset.destinationNode === 'root/scope1')!
    const two = paths.find((path) => path.dataset.destinationNode === 'root/scope2')!
    const shared: { x: number; y: number }[] = []
    for (let along = 0; along < one.getTotalLength(); along += 2) {
      const point = one.getPointAtLength(along)
      if (!two.isPointInStroke(point)) continue
      const { x, y } = point.matrixTransform(one.getScreenCTM()!)
      if (document.elementFromPoint(x, y)?.closest('[data-hit]')) shared.push({ x, y })
    }
    if (!shared.length) throw new Error('No shared stretch of the two routes can be pressed')
    return shared[Math.floor(shared.length / 2)]!
  })
  for (const name of ['scope2', 'scope1']) {
    const id = await route(name).getAttribute('data-wire')
    const label = await centre(page.locator(`[data-label="${id}"]`))
    await page.mouse.click(label.x, label.y)
    const title = inspector(page).locator('h2')
    await expect(title).toHaveText(`dut.bands → ${name}.x`)
    await expect
      .poll(() =>
        page.evaluate(
          ({ x, y }) => document.elementFromPoint(x, y)?.closest('[data-hit]')?.getAttribute('data-hit'),
          at,
        ),
      )
      .toBe(id)
    await page.mouse.click(at.x, at.y)
    await settled(page)
    await expect(title).toHaveText(`dut.bands → ${name}.x`)
  }
  // A raised wire must still leave the port dot available.
  const dot = await centre(node(page, 'root/dut').locator('[data-port="bands"]'))
  await page.mouse.click(dot.x, dot.y)
  await expect(subtitle(page)).toHaveText('Output of dut')
})

test('the inspector names equal-shaped ports and accepts a click on the name', async ({ page }) => {
  await page.goto(url)
  await pressTitle(body(page, 'check'))
  const inputs = inspector(page).getByRole('region', { name: 'Inputs' })
  for (const name of ['psd0', 'psd1', 'psd2']) {
    await expect(inputs.getByRole('button', { name: `${name} <f8 (2, 256)` })).toBeVisible()
  }
  const label = await centre(inputs.getByText('psd1', { exact: true }))
  await page.mouse.click(label.x, label.y)
  await expect(inspector(page).locator('h2')).toHaveText('psd1')
})

test('a selected literal keeps consecutive spaces on screen', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  structure.description.blocks[0]!.parameters.noise = { kind: 'literal', value: 'a  b' }
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  await page.getByRole('navigation').getByRole('button', { name: 'Inspect root' }).click()
  const literal = inspector(page).locator('.wb-fact').filter({ hasText: 'noise' }).locator('.wb-fact-value')
  expect(await literal.innerText()).toBe('"a  b"')
})

for (const damage of ['missing reason', 'null context dtype']) {
  test(`load reports a ${damage} before any selection`, async ({ page }) => {
    const structure = readStructure(loadFixture('ddc'))
    if (damage === 'missing reason') {
      Object.assign(structure.description, { unresolved: [{ path: 'root', declaration: null, fact: 'channels' }] })
    } else {
      Object.assign(structure.description.blocks[0]!.context!, { dtype: null })
    }
    await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
    await page.goto(url)
    await expect(page.getByRole('alert')).toHaveText(/(Block|Unresolved) record 0 of the description is incomplete/)
    await expect(page.getByRole('main')).toBeHidden()
  })
}

test('non-text facts fail before React renders or the selection changes', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  const dut = structure.description.blocks.find((record) => record.path === 'root/dut')!
  Object.assign(dut.storage!, { bands: { invalid: true } })
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  await pressTitle(body(page, 'stim'))
  await port(page, 'root/dut', 'bands').click()
  await expect(page.getByRole('alert')).toContainText('Expected text for each inspection fact.')
  await page.goto(url + '#root/dut')
  await expect(scope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(inspector(page).locator('h2')).toHaveText('stim')
})

test('a rejected inspector row cannot take focus from the next diagram selection', async ({ page }) => {
  const structure = readStructure(loadFixture('ddc'))
  const dut = structure.description.blocks.find((record) => record.path === 'root/dut')!
  // The bands port is readable. Its Block row reaches a damaged declaration on another port.
  Object.assign(
    dut.declarations.find((declaration) => declaration.name === 'x')!,
    { shape: [null] },
  )
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url + '#root/dut')
  await port(page, 'root/dut', 'bands').click()
  await inspector(page).getByRole('button', { name: 'Block root/dut' }).press('Enter')
  await expect(page.getByRole('alert')).toContainText('cannot be read')
  const nav = page.getByRole('navigation')
  const current = nav.getByRole('button')
  await expect(current).toHaveAttribute('aria-disabled', 'true')
  await expect(current).toBeFocused()
  await nav.getByRole('link', { name: 'root' }).click()
  await expect(subtitle(page)).toHaveText('Output of dut')
  await pressTitle(body(page, 'stim'))
  await expect(inspector(page).locator('h2')).toHaveText('stim')
  await expect(body(page, 'stim')).toBeFocused()
})

test('the inspector starts a new item at the top and keeps diagram focus', async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 430 })
  await page.goto(url)
  await pressTitle(body(page, 'check'))
  const panel = inspector(page)
  await expect(panel.locator('h2')).toHaveText('check')
  await panel.evaluate((element) => {
    element.scrollTop = element.scrollHeight
  })
  await expect(panel.locator('h2')).not.toBeInViewport()
  await pressTitle(body(page, 'dut'))
  await expect(panel.locator('h2')).toHaveText('dut')
  await expect(panel.locator('h2')).toBeInViewport()
  await expect(panel.getByRole('link', { name: 'Open dut' })).toBeInViewport()
  expect(await panel.evaluate((element) => element.scrollTop)).toBe(0)
  await expect(body(page, 'dut')).toBeFocused()
})

test('on a narrow screen clearing only moves inspector focus to the current breadcrumb', async ({ page }) => {
  await page.setViewportSize({ width: 412, height: 839 })
  await page.goto(url)
  const dut = body(page, 'dut')
  const current = page.getByRole('navigation').getByRole('button', { name: 'Inspect root' })
  const clear = inspector(page).getByRole('button', { name: 'Clear the selection' })
  for (const key of ['Enter', 'Escape']) {
    await dut.press('Enter')
    await clear.press(key)
    await expect(inspector(page)).toBeHidden()
    await expect(current).toBeFocused()
    await expect(current).toHaveCSS('outline-style', 'solid')
  }
  await dut.press('Enter')
  await expect(clear).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(inspector(page)).toBeHidden()
  await expect(dut).toBeFocused()
})

test('the narrow inspector keeps a manual pan unless it would hide every node', async ({ page }) => {
  await page.setViewportSize({ width: 412, height: 839 })
  await page.goto(url)
  await expect(scope(page)).toHaveAttribute('data-scope', 'root')
  const pan = async (dy: number) => {
    await page.mouse.move(200, 120)
    await page.mouse.down()
    await page.mouse.move(200, 120 + dy, { steps: 5 })
    await page.mouse.up()
    await settled(page)
  }
  await pan(20)
  const chosen = await viewport(page)
  const dut = body(page, 'dut')
  await pressTitle(dut)
  await expect(inspector(page).locator('h2')).toHaveText('dut')
  await expect(dut).toBeInViewport()
  expect(await viewport(page)).toBe(chosen)
  await page.keyboard.press('Escape')
  await expect(inspector(page)).toBeHidden()
  await pan(155)
  const before = await viewport(page)
  await pressTitle(dut)
  await expect(inspector(page).locator('h2')).toHaveText('dut')
  await expect.poll(() => viewport(page)).not.toBe(before)
  for (const drawn of await page.locator('[data-node]').all()) await expect(drawn).toBeInViewport({ ratio: 0.99 })
})
