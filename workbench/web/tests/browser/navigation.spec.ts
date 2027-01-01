// Exercise navigation through the launched page, including real browser history.
import { expect, test, type CDPSession, type Locator, type Page } from '@playwright/test'
import { block, loadFixture, ownedConnections, type RawStructure } from '../fixtures'
import { workbenchUrl } from './launchers'

const url = workbenchUrl('ddc')
const model = loadFixture('ddc')
// The inspector offers the same link for a selected composite. These are the diagram's own.
const open = (page: Page, name: string) =>
  page.getByRole('main').getByRole('link', { name: `Open ${name}`, exact: true })
const body = (page: Page, name: string) => page.getByRole('button', { name: `Inspect ${name}`, exact: true })
const hierarchy = (page: Page) => page.getByRole('navigation', { name: 'Block hierarchy' })
const viewport = (page: Page) => page.locator('.react-flow__viewport').evaluate((view) => view.style.transform)
const centre = async (locator: Locator) => {
  const { x, y, width, height } = (await locator.boundingBox())!
  return { x: x + width / 2, y: y + height / 2 }
}
// A fitted scale that is not a round number leaves a block a fraction of a pixel short of whole.
const WHOLE = 0.99
/** The link under a point of the page, by its name. */
const linkAt = (page: Page, { x, y }: { x: number; y: number }) =>
  page.evaluate(([x, y]) => document.elementFromPoint(x!, y!)?.closest('a')?.getAttribute('aria-label'), [x, y])

// One composite inside another, each alone in its scope, so both are drawn in the same place.
function nested(): RawStructure {
  const structure = loadFixture('time-domain')
  const shell = block(structure, 'root')
  structure.description.blocks = [
    { ...shell, children: ['root/a'] },
    { ...shell, path: 'root/a', children: ['root/a/b'] },
    { ...shell, path: 'root/a/b', children: ['root/a/b/tone'] },
    { ...block(structure, 'root/tone'), path: 'root/a/b/tone' },
  ]
  structure.description.connections = []
  return structure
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
  expect(problems).toEqual([])
})

async function expectScope(page: Page, path: string, fixture = model) {
  const diagram = page.locator('[data-scope]')
  await expect(diagram).toHaveAttribute('data-scope', path)
  const definition = block(fixture, 'root').definition.qualname
  await expect(page).toHaveTitle(`${path.split('/').join(' / ')} · ${definition} · Graphion Workbench`)
  await expect(hierarchy(page).getByRole('listitem')).toHaveText(path.split('/'))
  await expect(hierarchy(page).locator('[aria-current="page"]')).toHaveText(path.split('/').at(-1)!)
  await expect(diagram.locator('[data-kind="block"] .wb-title')).toHaveText(
    block(fixture, path).children.map((child) => child.split('/').at(-1)!),
  )
  await expect(diagram.locator('path[data-wire]')).toHaveCount(ownedConnections(fixture, path).length)
}

test('follow composite links and breadcrumbs in one snapshot, with no link on a leaf or a port', async ({ page }) => {
  let reads = 0
  page.on('request', (request) => {
    if (request.url().endsWith('/structure.json')) reads++
  })
  await page.goto(url)
  await expectScope(page, 'root')
  await expect(page.locator('[data-node] a')).toHaveCount(1)
  await open(page, 'dut').click()
  await expectScope(page, 'root/dut')
  await expect(hierarchy(page).locator('[aria-current]')).toBeFocused()
  await expect(page.locator('[data-kind="input"] .wb-title')).toHaveText('x')
  await expect(page.locator('[data-kind="output"] .wb-title')).toHaveText('bands')
  await expect(page.locator('[data-label]')).toHaveText(['→ [0:2]', '→ [2:4]', '→ [4:6]'])
  await expect(page.locator('[data-node] a')).toHaveCount(3)

  await open(page, 'ddc1').press('Enter')
  await expectScope(page, 'root/dut/ddc1')
  await expect(page.locator('[data-node] a')).toHaveCount(0)
  await hierarchy(page).getByRole('link', { name: 'dut' }).press('Enter')
  await expectScope(page, 'root/dut')
  await open(page, 'ddc2').click()
  await expectScope(page, 'root/dut/ddc2')
  await hierarchy(page).getByRole('link', { name: 'root' }).click()
  await expectScope(page, 'root')
  expect(reads).toBe(1)
})

test('a modified click can open the real scope link in another tab', async ({ page, context }) => {
  await page.goto(url)
  const opened = context.waitForEvent('page')
  await open(page, 'dut').click({ modifiers: ['ControlOrMeta'] })
  const tab = await opened
  await expectScope(tab, 'root/dut')
  await expectScope(page, 'root')
  await expect(page).toHaveURL(url)
  await tab.close()
})

test('one entry per scope change, including a jump up two levels', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  const length = () => page.evaluate(() => history.length)
  const initial = await length()
  await open(page, 'dut').click()
  await open(page, 'ddc1').click()
  await expectScope(page, 'root/dut/ddc1')
  await hierarchy(page).getByRole('link', { name: 'root' }).press('Enter')
  await expectScope(page, 'root')
  await expect(page).toHaveURL(url + '#root')
  expect(await length()).toBe(initial + 3)
  await page.goBack()
  await expectScope(page, 'root/dut/ddc1')
  await page.goBack()
  await expectScope(page, 'root/dut')
  await page.goForward()
  await expectScope(page, 'root/dut/ddc1')
  expect(await length()).toBe(initial + 3)
})

test('a malformed address replaces just the bad entry and Back still works', async ({ page }) => {
  await page.goto(url + '#root/dut')
  await expectScope(page, 'root/dut')
  await page.goto(url + '#root/%zz')
  await expectScope(page, 'root')
  await expect(page).toHaveURL(url + '#root')
  await page.goBack()
  await expectScope(page, 'root/dut')
})

test('Back and Forward restore each manual view and Fit follows the current canvas size', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  const initial = await viewport(page)
  await page.mouse.move(100, 120)
  await page.mouse.down()
  await page.mouse.move(160, 170, { steps: 4 })
  await page.mouse.up()
  const panned = await viewport(page)
  expect(panned).not.toBe(initial)
  await open(page, 'dut').click()
  await expectScope(page, 'root/dut')
  const inside = await viewport(page)
  await page.getByRole('button', { name: /zoom out/i }).click()
  await expect.poll(() => viewport(page)).not.toBe(inside)
  const zoomed = await viewport(page)

  await page.goBack()
  await expectScope(page, 'root')
  expect(await viewport(page)).toBe(panned)
  await page.goForward()
  await expectScope(page, 'root/dut')
  expect(await viewport(page)).toBe(zoomed)

  await page.getByRole('button', { name: 'Fit view' }).click()
  await expect.poll(() => viewport(page)).toBe(inside)
  await hierarchy(page).getByRole('link', { name: 'root' }).click()
  await expectScope(page, 'root')
  expect(await viewport(page)).toBe(panned)
  await page.setViewportSize({ width: 580, height: 380 })
  await open(page, 'dut').click()
  await expectScope(page, 'root/dut')
  expect(await viewport(page)).not.toBe(inside)
  for (const node of await page.locator('[data-node]').all()) await expect(node).toBeInViewport({ ratio: WHOLE })
})

test('a direct link and a reload open the requested scope, while a leaf link returns to root', async ({ page }) => {
  await page.goto(url + '#root/dut/ddc0')
  await expectScope(page, 'root/dut/ddc0')
  const fitted = await viewport(page)
  await page.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(() => viewport(page)).not.toBe(fitted)
  await page.reload()
  await expectScope(page, 'root/dut/ddc0')
  expect(await viewport(page)).toBe(fitted)
  await page.goto(url + '#root/dut/ddc0/fir')
  await expectScope(page, 'root')
  await expect(page).toHaveURL(url + '#root')
})

for (const action of ['Open', 'ancestor', 'Clear']) {
  test(`holding Enter on ${action} cannot also inspect the newly focused breadcrumb`, async ({ page }) => {
    const goingUp = action === 'ancestor'
    await page.goto(goingUp ? url + '#root/dut' : url)
    const selected = goingUp ? 'ddc0' : 'stim'
    await body(page, selected).press('Enter')
    const title = page.locator('#inspector h2')
    await expect(title).toHaveText(selected)

    const trigger = goingUp
      ? hierarchy(page).getByRole('link', { name: 'root' })
      : action === 'Open'
        ? open(page, 'dut')
        : page.getByRole('button', { name: 'Clear the selection' })
    await trigger.focus()
    await page.keyboard.down('Enter')
    const name = action === 'Open' ? 'dut' : 'root'
    await expect(hierarchy(page).getByRole('button', { name: `Inspect ${name}` })).toBeFocused()
    // A second keydown before keyup is a repeat. A fresh press must still inspect.
    await page.keyboard.down('Enter')
    await page.keyboard.up('Enter')
    await page.evaluate(() => new Promise(requestAnimationFrame))
    if (action === 'Clear') await expect(title).toHaveCount(0)
    else await expect(title).toHaveText(selected)
    await page.keyboard.press('Enter')
    await expect(title).toHaveText(name)
  })
}

for (const action of ['Enter', 'Escape', 'click']) {
  test(`a broken inner scope ignores ${action} and leaves a way back`, async ({ page }) => {
    const damaged = loadFixture('ddc')
    const connection = ownedConnections(damaged, 'root/dut')[0]!
    connection.source.port = 'missing'
    await page.route('**/structure.json', (route) => route.fulfill({ json: damaged }))
    await page.goto(url)
    await expectScope(page, 'root')
    await body(page, 'stim').press('Enter')
    await open(page, 'dut').click()
    await expect(page.getByRole('alert')).toContainText(`${connection.source.path}.missing`)
    await expect(page.getByRole('button', { name: 'Back to diagram' })).toHaveCount(0)
    await expect(page.getByRole('main')).toBeHidden()
    const current = hierarchy(page).getByRole('button')
    await expect(current).toHaveAttribute('aria-disabled', 'true')
    await expect(current).toBeFocused()
    if (action === 'click') {
      // Playwright's locator.click() respects aria-disabled. Send a real pointer press.
      const at = await centre(current)
      await page.mouse.click(at.x, at.y)
    } else {
      await page.keyboard.press(action)
    }
    await page.keyboard.press('Shift+Tab')
    await expect(hierarchy(page).getByRole('link', { name: 'root' })).toBeFocused()
    await page.keyboard.press('Enter')
    await expectScope(page, 'root')
    await expect(open(page, 'dut')).toBeInViewport()
    await expect(page.getByRole('alert')).toBeHidden()
    await expect(page.locator('#inspector h2')).toHaveText('stim')
    await expect(current).toBeEnabled()
    await current.click()
    await expect(page.locator('#inspector h2')).toHaveText('root')
  })
}

test('escaped names remain a single breadcrumb and leave room for the link icon', async ({ page }) => {
  const structure = loadFixture('time-domain')
  const name = 'bank/left~right #1 %20'
  const path = 'root/bank~1left~0right #1 %20'
  const child = path + '/tone'
  structure.description.blocks = [
    { ...block(structure, 'root'), children: [path] },
    { ...block(structure, 'root'), path, children: [child] },
    { ...block(structure, 'root/tone'), path: child },
  ]
  structure.description.connections = []
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.setViewportSize({ width: 375, height: 480 })
  await page.goto(url)
  const link = open(page, name)
  await expect(link).toBeVisible()
  const gap = await link.evaluate((anchor) => {
    const text = document.createRange()
    text.selectNodeContents(anchor.parentElement!.querySelector('.wb-title')!)
    return anchor.querySelector('svg')!.getBoundingClientRect().left - text.getBoundingClientRect().right
  })
  expect(gap).toBeGreaterThan(0)
  await link.click()
  await expect(page).toHaveURL(url + '#root/bank~1left~0right%20%231%20%2520')
  await expect(hierarchy(page).getByRole('listitem')).toHaveText(['root', name])
  await expect(page).toHaveTitle(`root / ${name} · TimeDomain · Graphion Workbench`)
  const current = hierarchy(page).locator('[aria-current]')
  await expect(current).toBeInViewport({ ratio: 1 })
  await expect(page.locator('[data-kind="block"] .wb-title')).toHaveText('tone')
  await page.setViewportSize({ width: 900, height: 480 })
  await expect(hierarchy(page).getByRole('link', { name: 'root' })).toBeInViewport({ ratio: 1 })
  await page.setViewportSize({ width: 375, height: 480 })
  await expect(current).toBeInViewport({ ratio: 1 })
})

test('a drag that starts on a composite pans the diagram and opens nothing', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  const before = await viewport(page)
  const from = await centre(open(page, 'dut'))
  await page.mouse.move(from.x, from.y)
  await page.mouse.down()
  // The release is still over the block, where a click would open it.
  await page.mouse.move(from.x + 30, from.y + 15, { steps: 6 })
  await page.mouse.up()
  await expect.poll(() => viewport(page)).not.toBe(before)
  await expect(page).toHaveURL(url)
  await expectScope(page, 'root')
  await expect(open(page, 'dut')).toBeInViewport({ ratio: 1 })
  await open(page, 'dut').click()
  await expectScope(page, 'root/dut')
})

test('a double click opens one level, and a later click opens the next', async ({ page }) => {
  await page.route('**/structure.json', (route) => route.fulfill({ json: nested() }))
  await page.goto(url)
  const at = await centre(open(page, 'a'))
  await page.mouse.click(at.x, at.y)
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a')
  // The opened scope drew its own composite under the pointer.
  expect(await linkAt(page, at)).toBe('Open b')
  await page.mouse.down({ clickCount: 2 })
  await page.mouse.up({ clickCount: 2 })
  await expect(page).toHaveURL(url + '#root/a')
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a')
  await open(page, 'b').click()
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a/b')
  await expect(hierarchy(page).getByRole('listitem')).toHaveText(['root', 'a', 'b'])
})

test('a remembered view that would show an empty canvas gives way to a fitted one', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  await page.mouse.move(60, 120)
  await page.mouse.down()
  await page.mouse.move(560, 420, { steps: 6 })
  await page.mouse.up()
  const panned = await viewport(page)
  await open(page, 'dut').click()
  await expectScope(page, 'root/dut')
  // In the same window the reader's view of root comes back as it was left.
  await page.goBack()
  await expectScope(page, 'root')
  expect(await viewport(page)).toBe(panned)
  await page.goForward()
  await expectScope(page, 'root/dut')
  // In a window this small that view would hold no block at all.
  await page.setViewportSize({ width: 500, height: 400 })
  await page.goBack()
  await expectScope(page, 'root')
  for (const node of await page.locator('[data-node]').all()) await expect(node).toBeInViewport({ ratio: WHOLE })
  // Fitted again, the scope follows the window as a new one does.
  const fitted = await viewport(page)
  await page.setViewportSize({ width: 900, height: 600 })
  await expect.poll(() => viewport(page)).not.toBe(fitted)
  for (const node of await page.locator('[data-node]').all()) await expect(node).toBeInViewport({ ratio: WHOLE })
})

async function zoomToMaximum(page: Page) {
  const zoom = page.getByRole('button', { name: /zoom in/i })
  while (await zoom.isEnabled()) await zoom.click()
}

test('Tab brings a composite that was panned out of sight into view before Enter opens it', async ({ page }) => {
  // At maximum zoom the window must fit one branch but not two. This keeps
  // the next branch out of view regardless of the output port's alignment.
  await page.setViewportSize({ width: 1280, height: 400 })
  await page.goto(url + '#root/dut')
  await expectScope(page, 'root/dut')
  await zoomToMaximum(page)
  for (let drag = 0; drag < 4; drag++) {
    await page.mouse.move(640, 350)
    await page.mouse.down()
    await page.mouse.move(640, 80, { steps: 5 })
    await page.mouse.up()
  }
  const blocks = page.locator('[data-kind="block"]')
  for (const node of await blocks.all()) await expect(node).not.toBeInViewport()

  // Backwards from the controls, a block's way in comes before its body and brings the block back too.
  // At the largest scale the zoom in button is disabled and takes no focus.
  await page.getByRole('button', { name: /zoom out/i }).focus()
  await page.keyboard.press('Shift+Tab')
  await expect(body(page, 'port root/dut.bands')).toBeFocused()
  await expect(page.locator('[data-kind="output"]')).toBeInViewport({ ratio: 1 })
  await page.keyboard.press('Shift+Tab')
  await page.keyboard.press('Shift+Tab')
  await expect(page.getByRole('button', { name: 'Expand ddc2' })).toBeFocused()
  await page.keyboard.press('Shift+Tab')
  await expect(body(page, 'ddc2')).toBeFocused()
  const middle = page.locator('[data-node="root/dut/ddc1"]')
  await expect(middle).not.toBeInViewport({ ratio: 1 })
  await page.keyboard.press('Shift+Tab')
  await expect(open(page, 'ddc1')).toBeFocused()
  await expect(middle).toBeInViewport({ ratio: 1 })

  // Forwards, the scope's own input comes first, then each block's body and its way in.
  await hierarchy(page).getByRole('link', { name: 'root' }).focus()
  await page.keyboard.press('Tab')
  await expect(hierarchy(page).getByRole('button', { name: 'Inspect dut' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(body(page, 'port root/dut.x')).toBeFocused()
  await expect(page.locator('[data-kind="input"]')).toBeInViewport({ ratio: 1 })
  await page.keyboard.press('Tab')
  await expect(body(page, 'ddc0')).toBeFocused()
  await expect(page.locator('[data-node="root/dut/ddc0"]')).toBeInViewport({ ratio: 1 })
  await page.keyboard.press('Tab')
  await expect(page.getByRole('button', { name: 'Expand ddc0' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(open(page, 'ddc0')).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(body(page, 'ddc1')).toBeFocused()
  await expect(page.locator('[data-node="root/dut/ddc1"]')).toBeInViewport({ ratio: 1 })
  await page.keyboard.press('Tab')
  await expect(page.getByRole('button', { name: 'Expand ddc1' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(open(page, 'ddc1')).toBeFocused()
  await page.keyboard.press('Enter')
  await expectScope(page, 'root/dut/ddc1')
})

test('Tab shows the entire block when the available width barely fits it', async ({ page }) => {
  await page.goto(url + '#root/dut')
  await expectScope(page, 'root/dut')
  await zoomToMaximum(page)
  const block = page.locator('[data-node="root/dut/ddc0"]')
  // Leave three pixels beyond the zoomed block and the strip reserved for the controls.
  const width = Math.ceil((await block.boundingBox())!.width) + 48 + 3
  await page.setViewportSize({ width, height: 650 })
  await expect(block).not.toBeInViewport({ ratio: 0.5 })
  await body(page, 'port root/dut.x').focus()
  await page.keyboard.press('Tab')
  await expect(body(page, 'ddc0')).toBeFocused()
  await expect(block).toBeInViewport({ ratio: WHOLE })
})

test('a press on a block that is half out of view acts on it where it is', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  const block = page.locator('[data-node="root/dut"]')
  const box = (await block.boundingBox())!
  // Drag the canvas until the left edge of the window cuts the block in half.
  await page.mouse.move(box.x - 30, box.y - 40)
  await page.mouse.down()
  await page.mouse.move(-30 - box.width / 2, box.y - 40, { steps: 6 })
  await page.mouse.up()
  await expect(block).toBeInViewport()
  await expect(block).not.toBeInViewport({ ratio: 0.6 })
  const cut = await viewport(page)
  // Only focus from the keyboard brings a block into view. A press must not move its target.
  await page.mouse.move(box.width / 4, box.y + box.height - 6)
  await page.mouse.down()
  await expect(body(page, 'dut')).toBeFocused()
  expect(await viewport(page)).toBe(cut)
  await page.mouse.up()
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  expect(await viewport(page)).toBe(cut)
  const control = await centre(open(page, 'dut'))
  await page.mouse.move(control.x, control.y)
  await page.mouse.down()
  expect(await viewport(page)).toBe(cut)
  await page.mouse.up()
  await expectScope(page, 'root/dut')
})

test('a block whose name cannot be written into an address is drawn without a link', async ({ page }) => {
  const structure = loadFixture('time-domain')
  const path = 'root/lone\ud800'
  structure.description.blocks = [
    { ...block(structure, 'root'), children: [path] },
    { ...block(structure, 'root'), path, children: [path + '/tone'] },
    { ...block(structure, 'root/tone'), path: path + '/tone' },
  ]
  structure.description.connections = []
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root')
  await expect(page.locator('.wb-composite')).toHaveCount(1)
  await expect(page.locator('.wb-composite')).toBeInViewport({ ratio: 1 })
  await expect(page.locator('[data-node] a')).toHaveCount(0)
  await expect(page.getByRole('status')).toBeHidden()
  await page.locator('.wb-disclosure').click()
  await expect(body(page, 'tone')).toBeVisible()
  // No address spells the name either, so one that tries returns to the root.
  await page.goto(url + '#root/lone%ED%A0%80')
  await expect(page).toHaveURL(url + '#root')
  await expect(page.locator('.wb-composite')).toHaveCount(1)
})

// Chrome counts taps by the times the events carry, so a double tap stays one
// however long the page takes to answer the first.
async function tap(session: CDPSession, { x, y }: { x: number; y: number }, seconds: number) {
  await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }], timestamp: seconds })
  await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [], timestamp: seconds + 0.03 })
}

test.describe('by touch', () => {
  test.use({ hasTouch: true })

  test('a tap opens a composite and a finger that starts on one pans or zooms the diagram', async ({ page }) => {
    const session = await page.context().newCDPSession(page)
    await page.goto(url)
    await expectScope(page, 'root')
    const from = await centre(open(page, 'dut'))
    const touch = (type: 'touchStart' | 'touchMove' | 'touchEnd', points: { x: number; y: number }[]) =>
      session.send('Input.dispatchTouchEvent', { type, touchPoints: points.map((point, id) => ({ ...point, id })) })

    const before = await viewport(page)
    await touch('touchStart', [from])
    for (let step = 1; step <= 6; step++) await touch('touchMove', [{ x: from.x + 10 * step, y: from.y + 15 * step }])
    await touch('touchEnd', [])
    await expect.poll(() => viewport(page)).not.toBe(before)
    await expect(page).toHaveURL(url)
    await expectScope(page, 'root')

    // A pan changes the transform too. Spreading two fingers must enlarge the block.
    await page.getByRole('button', { name: 'Fit view' }).tap()
    await expect.poll(() => viewport(page)).toBe(before)
    const blockWidth = () =>
      page.locator('[data-node="root/dut"]').evaluate((node) => node.getBoundingClientRect().width)
    const fittedWidth = await blockWidth()
    const pinch = (spread: number) => [
      { x: from.x - 10 - spread, y: from.y },
      { x: from.x + 10 + spread, y: from.y },
    ]
    await touch('touchStart', pinch(0))
    for (let step = 1; step <= 6; step++) await touch('touchMove', pinch(10 * step))
    await touch('touchEnd', [])
    await expect.poll(blockWidth).toBeGreaterThan(fittedWidth)
    await expectScope(page, 'root')

    await page.getByRole('button', { name: 'Fit view' }).tap()
    await expect.poll(() => viewport(page)).toBe(before)
    await open(page, 'dut').tap()
    await expectScope(page, 'root/dut')
    await hierarchy(page).getByRole('link', { name: 'root' }).tap()
    await expectScope(page, 'root')
  })

  test('a double tap cannot climb two ancestors when the breadcrumb trail scrolls', async ({ page }) => {
    // The long final name scrolls the trail. Once it disappears, root moves under the finger.
    const json = JSON.stringify(model).replaceAll('root/dut/ddc0', 'root/dut/channelizer_0')
    await page.route('**/structure.json', (route) => route.fulfill({ body: json, contentType: 'application/json' }))
    await page.setViewportSize({ width: 350, height: 800 })
    await page.goto(url + '#root/dut/channelizer_0')
    const session = await page.context().newCDPSession(page)
    const at = await centre(hierarchy(page).getByRole('link', { name: 'dut', exact: true }))
    const now = Date.now() / 1000
    await tap(session, at, now)
    await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/dut')
    const root = hierarchy(page).getByRole('link', { name: 'root' })
    expect(await root.evaluate((link, { x, y }) => link === document.elementFromPoint(x, y), at)).toBe(true)
    await root.evaluate((link) => {
      link.addEventListener(
        'click',
        (event) => {
          if (event instanceof MouseEvent) document.body.dataset.tapCount = String(event.detail)
        },
        { once: true },
      )
    })
    await tap(session, at, now + 0.15)
    await expect(page.locator('body')).toHaveAttribute('data-tap-count', '2')
    await expect(page).toHaveURL(url + '#root/dut')
    await tap(session, at, now + 5)
    await expectScope(page, 'root')
  })

  test('a double tap opens one level', async ({ page }) => {
    await page.route('**/structure.json', (route) => route.fulfill({ json: nested() }))
    const session = await page.context().newCDPSession(page)
    await page.goto(url)
    const at = await centre(open(page, 'a'))
    const now = Date.now() / 1000
    await tap(session, at, now)
    await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a')
    expect(await linkAt(page, at)).toBe('Open b')
    await tap(session, at, now + 0.15)
    await expect(page).toHaveURL(url + '#root/a')
    await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a')
    // A tap of its own, later, opens the next level.
    await tap(session, at, now + 5)
    await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/a/b')
  })
})

test('the current breadcrumb inspects even a root without ports or wires', async ({ page }) => {
  const structure = nested()
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(url)
  await expectScope(page, 'root', structure)
  const current = hierarchy(page).getByRole('button', { name: 'Inspect root' })
  const before = await viewport(page)
  const length = await page.evaluate(() => history.length)
  await page.keyboard.press('Tab')
  await expect(current).toBeFocused()
  await page.keyboard.press('Enter')
  const title = page.locator('#inspector h2')
  await expect(title).toHaveText('root')
  await expect(page).toHaveURL(url)
  expect(await page.evaluate(() => history.length)).toBe(length)
  expect(await viewport(page)).toBe(before)
  await open(page, 'a').click()
  await expectScope(page, 'root/a', structure)
  await expect(title).toHaveText('root')
  await hierarchy(page).getByRole('button', { name: 'Inspect a' }).click()
  await expect(title).toHaveText('a')
  await expect(page).toHaveURL(url + '#root/a')
})

test('a double click on an ancestor navigates without selecting the new current breadcrumb', async ({ page }) => {
  await page.goto(url + '#root/dut')
  await expectScope(page, 'root/dut')
  await body(page, 'ddc0').press('Enter')
  const title = page.locator('#inspector h2')
  await expect(title).toHaveText('ddc0')
  const at = await centre(hierarchy(page).getByRole('link', { name: 'root' }))
  await page.mouse.click(at.x, at.y)
  await expectScope(page, 'root')
  const current = hierarchy(page).getByRole('button', { name: 'Inspect root' })
  await expect(current).toBeFocused()
  expect(await current.evaluate((button, at) => button === document.elementFromPoint(at.x, at.y), at)).toBe(true)
  await page.mouse.down({ clickCount: 2 })
  await page.mouse.up({ clickCount: 2 })
  await page.evaluate(() => new Promise(requestAnimationFrame))
  await expect(title).toHaveText('ddc0')
  await current.click()
  await expect(title).toHaveText('root')
})

test('Tab reveals the chevron even when the composite cannot fit', async ({ page }) => {
  const structure = nested()
  const name = 'FrameRateConversionAndChannelSelectionPipeline'
  const wide = JSON.parse(JSON.stringify(structure).replaceAll('root/a', 'root/' + name)) as RawStructure
  await page.route('**/structure.json', (route) => route.fulfill({ json: wide }))
  await page.setViewportSize({ width: 800, height: 670 })
  await page.goto(url)
  await expectScope(page, 'root', wide)
  await zoomToMaximum(page)
  await hierarchy(page).getByRole('button').focus()
  await page.keyboard.press('Tab')
  await expect(body(page, name)).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('button', { name: 'Expand ' + name })).toBeFocused()
  const link = open(page, name)
  await expect(link).not.toBeInViewport()
  await page.keyboard.press('Tab')
  await expect(link).toBeFocused()
  await expect(link).toBeInViewport({ ratio: WHOLE })
  await page.keyboard.press('Enter')
  await expectScope(page, 'root/' + name, wide)
})

const toggle = (page: Page, path: string) => page.locator(`[data-node="${path}"] .wb-disclosure`)
const fit = (page: Page) => page.getByRole('button', { name: 'Fit view' }).click()

test('a failed expansion returns to the working drawing and selection without reloading', async ({ page }) => {
  const damaged = loadFixture('ddc')
  ownedConnections(damaged, 'root/dut')[0]!.source.port = 'missing'
  await page.route('**/structure.json', (route) => route.fulfill({ json: damaged }))
  await page.goto(url)
  await body(page, 'stim').press('Enter')
  const dut = toggle(page, 'root/dut')
  await dut.click()
  await expect(page.getByRole('alert')).toContainText('missing')
  await page.getByRole('button', { name: 'Back to diagram' }).press('Enter')
  await expectScope(page, 'root')
  await expect(dut).toHaveAttribute('aria-expanded', 'false')
  await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  await expect(page.locator('#inspector h2')).toHaveText('stim')
  await expect(page).toHaveURL(url)
})

async function expectAnchored(control: Locator, before: { x: number; y: number; width: number }) {
  await expect.poll(async () => {
    const after = (await control.boundingBox())!
    return Math.max(Math.abs(after.x - before.x), Math.abs(after.y - before.y), Math.abs(after.width - before.width))
  }).toBeLessThan(1)
}

test('nested disclosures hold their position and zoom, keep hidden selections and remember descendants', async ({ page }) => {
  await page.goto(url)
  await expectScope(page, 'root')
  const dut = toggle(page, 'root/dut')
  const branch = toggle(page, 'root/dut/ddc1')
  const fir = body(page, 'fir')
  const history = await page.evaluate(() => window.history.length)
  const first = (await dut.boundingBox())!
  await dut.click()
  await expect(dut).toHaveAccessibleName('Collapse dut')
  await expectAnchored(dut, first)
  await expect(page.locator('path[data-wire]')).toHaveCount(14)
  const second = (await branch.boundingBox())!
  await branch.press('Enter')
  await expect(branch).toHaveAttribute('aria-expanded', 'true')
  await expect(branch).toBeFocused()
  await expectAnchored(branch, second)
  await expect(page.locator('path[data-wire]')).toHaveCount(19)
  await expect(page.locator('[data-node="root/check"]')).not.toBeInViewport()
  const manual = await viewport(page)
  const width = () => page.locator('main').evaluate((node) => node.clientWidth)
  const original = await width()
  await page.setViewportSize({ width: 1300, height: 820 })
  await expect.poll(width).toBe(original + 20)
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))))
  expect(await viewport(page)).toBe(manual)
  await fit(page)
  await expect.poll(() => viewport(page)).not.toBe(manual)
  for (const node of await page.locator('[data-node]').all()) await expect(node).toBeInViewport({ ratio: WHOLE })

  await fir.press('Enter')
  await expect(fir).toHaveAttribute('aria-current', 'true')
  await branch.press('Space')
  await expect(branch).toHaveAttribute('aria-expanded', 'false')
  await expect(body(page, 'ddc1')).toHaveAccessibleDescription('Contains the selection')
  await branch.press('Enter')
  await expect(fir).toHaveAttribute('aria-current', 'true')
  const before = (await dut.boundingBox())!
  await dut.click()
  await expect(body(page, 'dut')).toHaveAccessibleDescription('Contains the selection')
  await expectAnchored(dut, before)
  await expect(page.locator('path[data-wire]')).toHaveCount(8)
  await expect(page.locator('[data-node="root/dut"] [data-port]')).toHaveCount(2)
  await expect(page.locator('#inspector h2')).toHaveText('fir')
  await dut.click()
  await expect(fir).toHaveAttribute('aria-current', 'true')
  await expect(branch).toHaveAttribute('aria-expanded', 'true')
  expect(await page.evaluate(() => window.history.length)).toBe(history)
  await expect(page).toHaveURL(url)
  await open(page, 'dut').click()
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/dut')
  await expect(fir).toHaveAttribute('aria-current', 'true')
  await page.goBack()
  await expect(dut).toHaveAttribute('aria-expanded', 'true')
  await expect(fir).toHaveAttribute('aria-current', 'true')
  await page.reload()
  await expectScope(page, 'root')
  await expect(dut).toHaveAttribute('aria-expanded', 'false')
  await expect(page.locator('#inspector h2')).toHaveCount(0)
})

test('diagram and inspector toggle the same composite once without navigating or changing selection', async ({ page }) => {
  await page.goto(url)
  const dut = toggle(page, 'root/dut')
  const panel = page.getByRole('complementary')
  await body(page, 'dut').press('Enter')
  const expand = panel.getByRole('button', { name: 'Expand dut' })
  const collapse = panel.getByRole('button', { name: 'Collapse dut' })
  const before = (await dut.boundingBox())!
  await expand.dblclick()
  await expect(dut).toHaveAttribute('aria-expanded', 'true')
  await expectAnchored(dut, before)
  await collapse.focus()
  await page.keyboard.down('Enter')
  await expect(expand).toBeFocused()
  await page.keyboard.down('Enter')
  await page.keyboard.up('Enter')
  await expect(dut).toHaveAttribute('aria-expanded', 'false')
  await expectAnchored(dut, before)
  await dut.dblclick()
  await expect(collapse).toBeVisible()
  await expect(body(page, 'dut')).toHaveAttribute('aria-current', 'true')
  await expect(page).toHaveURL(url)
  await panel.getByRole('link', { name: 'Open dut' }).click()
  await expectScope(page, 'root/dut')
  await expect(panel.locator('.wb-inspector-toggle')).toHaveCount(0)
})

test('overlapping requests keep both branches and distinguish children with the same name', async ({ page }) => {
  await page.goto(url)
  await toggle(page, 'root/dut').click()
  await expect(toggle(page, 'root/dut/ddc1')).toBeVisible()
  // Submit both requests and a selection before the first layout can finish.
  await page.evaluate(() => {
    for (const name of ['ddc0', 'ddc1']) {
      document.querySelector<HTMLButtonElement>(`[data-node="root/dut/${name}"] .wb-disclosure`)!.click()
    }
    document.querySelector<HTMLButtonElement>('[data-node="root/stim"] .wb-body')!.click()
  })
  await expect(body(page, 'root/dut/ddc0/fir')).toBeVisible()
  await expect(body(page, 'root/dut/ddc1/fir')).toBeVisible()
  await expect(body(page, 'stim')).toHaveAttribute('aria-current', 'true')
  await body(page, 'root/dut/ddc0/fir').press('Enter')
  await expect(page.locator('#inspector')).toContainText('root/dut/ddc0/fir')
})

test('a disclosure in the outgoing diagram cannot supersede entry into its parent', async ({ page }) => {
  await page.goto(url)
  await toggle(page, 'root/dut').click()
  await expect(toggle(page, 'root/dut/ddc1')).toBeVisible()
  await page.evaluate(() => {
    document.querySelector<HTMLAnchorElement>('[data-node="root/dut"] .wb-open')!.click()
    document.querySelector<HTMLButtonElement>('[data-node="root/dut/ddc1"] .wb-disclosure')!.click()
  })
  await expectScope(page, 'root/dut')
})

test('expanded boundaries, label targets and internal wires remain inspectable', async ({ page }) => {
  await page.goto(url)
  await toggle(page, 'root/dut').click()
  await expect(page.locator('path[data-wire]')).toHaveCount(14)
  await fit(page)
  const panel = page.locator('#inspector .wb-inspector')
  const dot = page.locator('[data-node="root/dut"] [data-port="bands"]')
  const at = await centre(dot)
  await page.mouse.click(at.x, at.y)
  await expect(panel).toHaveAttribute('data-kind', 'port')
  await expect(panel.locator('h2')).toHaveText('bands')
  const label = page.locator('[data-label]').filter({ hasText: '→ [2:4]' })
  const onLabel = await centre(label)
  await page.mouse.click(onLabel.x, onLabel.y)
  await expect(panel).toHaveAttribute('data-kind', 'wire')
  await expect(page.locator('.wb-selected [data-label]')).toHaveText('→ [2:4]')
  await toggle(page, 'root/dut').click()
  await expect(body(page, 'dut')).toHaveAccessibleDescription('Contains the selection')
  await toggle(page, 'root/dut').click()
  await expect(page.locator('.wb-selected [data-label]')).toHaveText('→ [2:4]')
})

test.describe('inline expansion by touch', () => {
  test.use({ hasTouch: true, viewport: { width: 412, height: 839 } })
  test('the disclosure and the unscaled inspector work at a narrow fit', async ({ page }) => {
    await page.goto(url)
    const dut = toggle(page, 'root/dut')
    const session = await page.context().newCDPSession(page)
    const now = Date.now() / 1000
    const at = await centre(dut)
    await tap(session, at, now)
    await expect(dut).toHaveAttribute('aria-expanded', 'true')
    await tap(session, at, now + 0.15)
    await expect(dut).toHaveAttribute('aria-expanded', 'true')
    await tap(session, at, now + 5)
    await expect(dut).toHaveAttribute('aria-expanded', 'false')
    const title = await centre(page.locator('[data-node="root/dut"] .wb-title'))
    await tap(session, title, now + 10)
    const panel = page.getByRole('complementary')
    const before = (await dut.boundingBox())!
    await tap(session, await centre(panel.getByRole('button', { name: 'Expand dut' })), now + 15)
    await expect(dut).toHaveAttribute('aria-expanded', 'true')
    await expectAnchored(dut, before)
    await tap(session, await centre(panel.getByRole('button', { name: 'Collapse dut' })), now + 20)
    await expect(dut).toHaveAttribute('aria-expanded', 'false')
    await expectAnchored(dut, before)
    await expect(panel.locator('h2')).toHaveText('dut')
  })
})
