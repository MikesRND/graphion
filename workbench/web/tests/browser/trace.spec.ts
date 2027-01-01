// Check what a reader can follow in the served diagram, including rows
// crossing an assembled output and hops outside the current scope.
import { expect, test, type Page } from '@playwright/test'
import { loadFixture } from '../fixtures'
import { workbenchUrl } from './launchers'

const url = workbenchUrl('ddc')
const panel = (page: Page) => page.getByRole('region', { name: 'Upstream trace' })
const hop = (page: Page, id: number) => panel(page).locator(`[data-hop="wire-${id}"]`)
const port = (page: Page, name: string) => page.getByRole('button', { name: 'Inspect port root/' + name, exact: true })
const wire = (page: Page, id: number) => page.locator(`path[data-wire="wire-${id}"]`)
const toggle = (page: Page, name: string) => page.getByRole('main').getByRole('button', { name, exact: true })
const visibleScope = (page: Page) => page.locator('[data-scope]')
const fit = (page: Page) => page.getByRole('button', { name: 'Fit view' }).click()
const transform = (page: Page) => page.locator('.react-flow__viewport').evaluate((el) => el.style.transform)

async function tracedWires(page: Page, ...indices: number[]) {
  const ids = () => page.locator('.wb-wire.wb-traced path[data-wire]').evaluateAll(
    (paths) => paths.map((path) => path.getAttribute('data-wire')).sort(),
  )
  await expect.poll(ids).toEqual(indices.map((i) => 'wire-' + i).sort())
}

test('the middle input keeps the same producer and rows while expanding, collapsing and entering', async ({ page }) => {
  await page.goto(url)
  const selected = port(page, 'scope1.x')
  await selected.click()
  const trace = panel(page)
  await expect(trace.locator('li')).toHaveCount(4)
  await expect(trace.locator('.wb-trace-rows')).toHaveText(['all', '[2:4]', 'all', 'all'])
  await expect(hop(page, 4)).toContainText('root/dut.bands')
  await expect(hop(page, 12)).toContainText('root/dut/ddc1.y')
  await expect(hop(page, 23)).toContainText('root/dut/ddc1/fir.y')
  await expect(hop(page, 23)).toContainText('Producer')
  const text = await trace.innerText()
  await tracedWires(page, 4)
  await expect(selected).toHaveAttribute('aria-current', 'true')
  await expect(port(page, 'dut.bands')).toHaveAccessibleDescription('On the upstream trace')
  // A horizontal SVG line has a zero-height box, even when its stroke is painted.
  await expect(page.locator('[data-label="wire-2"]')).toBeVisible()
  await expect(wire(page, 2)).toHaveCSS('visibility', 'visible')
  await expect(wire(page, 2)).toHaveCSS('stroke-width', '1.5px')
  expect(await wire(page, 4).evaluate((el) => getComputedStyle(el).stroke))
    .not.toEqual(await wire(page, 2).evaluate((el) => getComputedStyle(el).stroke))

  await toggle(page, 'Expand dut').click()
  await tracedWires(page, 4, 12)
  await fit(page)
  await toggle(page, 'Expand ddc1').click()
  await tracedWires(page, 4, 12, 23)
  await expect(port(page, 'dut/ddc1/fir.y')).toContainClass('wb-traced')
  await expect(port(page, 'dut/ddc1/fir.x')).not.toContainClass('wb-traced')
  await fit(page)
  const history = await page.evaluate(() => window.history.length)
  await hop(page, 23).click()
  await expect(page).toHaveURL(url)
  expect(await page.evaluate(() => window.history.length)).toBe(history)
  await toggle(page, 'Collapse dut').click()
  await tracedWires(page, 4)
  await expect(trace).toHaveText(text, { useInnerText: true })
  await page.getByRole('link', { name: 'Open dut' }).click()
  await tracedWires(page, 12, 23)
  await expect(visibleScope(page)).toHaveAttribute('data-scope', 'root/dut')
  await expect(trace).toHaveText(text, { useInnerText: true })
  await expect(port(page, 'dut.bands')).toHaveAccessibleDescription('On the upstream trace')
  await expect(page.locator('.wb-output.wb-traced')).toHaveCount(1)
  await page.goBack()
  await expect(selected).toHaveAttribute('aria-current', 'true')
  await page.keyboard.press('Escape')
  await expect(trace).toHaveCount(0)
  await expect(page.locator('.wb-traced')).toHaveCount(0)
})

test('a selected wire stays distinct while its hops reveal their scopes and survive history', async ({ page }) => {
  await page.goto(url)
  const label = page.locator('[data-label="wire-4"]')
  const box = (await label.boundingBox())!
  await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2)
  await expect(wire(page, 4).locator('..')).toContainClass('wb-selected')
  await tracedWires(page)
  await expect(panel(page).locator('ol')).toHaveCount(1)
  const title = page.locator('#inspector h2')
  await expect(title).toHaveText('dut.bands → scope1.x')
  await hop(page, 12).press('Enter')
  await expect(page).toHaveURL(url + '#root/dut')
  await tracedWires(page, 12)
  await expect(page.locator('.wb-selected')).toHaveCount(0)
  await hop(page, 23).click()
  await expect(page).toHaveURL(url + '#root/dut/ddc1')
  await tracedWires(page, 23)
  await expect(title).toHaveText('dut.bands → scope1.x')
  await page.goBack()
  await tracedWires(page, 12)
  await hop(page, 4).press('Space')
  await expect(page).toHaveURL(url + '#root')
  await expect(wire(page, 4).locator('..')).toContainClass('wb-selected')
  await expect(panel(page).locator('button')).toHaveCount(3)
})

test('a repeated hop pans a drawn wire back into view at the current zoom', async ({ page }) => {
  await page.goto(url)
  await port(page, 'scope1.x').click()
  await page.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(() => transform(page)).toContain('scale(1.')
  const zoom = (await transform(page)).split('scale')[1]
  const label = page.locator('[data-label="wire-4"]')
  for (let i = 0; i < 2; i++) {
    await page.mouse.move(140, 132)
    await page.mouse.down()
    await page.mouse.move(890, 132, { steps: 8 })
    await page.mouse.up()
    await expect(label).not.toBeInViewport()
    await hop(page, 4).press('Enter')
    await expect(label).toBeInViewport({ ratio: 0.99 })
    expect((await transform(page)).split('scale')[1]).toBe(zoom)
    await expect(hop(page, 4)).toBeFocused()
    await expect(port(page, 'scope1.x')).toHaveAttribute('aria-current', 'true')
    await expect(page).toHaveURL(url)
  }
})

test('bands shows three producers while selecting one contribution traces only its own rows', async ({ page }) => {
  await page.goto(url)
  await port(page, 'dut.bands').click()
  await expect(panel(page).locator('ol')).toHaveCount(3)
  await expect(panel(page).locator('li:first-child .wb-trace-rows')).toHaveText(['[0:2]', '[2:4]', '[4:6]'])
  await hop(page, 12).click()
  await tracedWires(page, 11, 12, 13)
  await page.getByRole('button', { name: 'From root/dut/ddc1.y', exact: true }).click()
  await expect(panel(page).locator('ol')).toHaveCount(1)
  await expect(panel(page).locator('.wb-trace-rows')).toHaveText(['[2:4]', 'all', 'all'])
  await expect(wire(page, 12).locator('..')).toContainClass('wb-selected')
  await toggle(page, 'Expand ddc1').click()
  await tracedWires(page, 23)
  await expect(wire(page, 12).locator('..')).toContainClass('wb-selected')
  const colour = (index: number) => wire(page, index).evaluate((el) => getComputedStyle(el).stroke)
  expect(new Set(await Promise.all([colour(11), colour(12), colour(23)])).size).toBe(3)
  await expect(wire(page, 12)).toHaveCSS('stroke-width', '3.5px')
  await expect(wire(page, 23)).toHaveCSS('stroke-width', '2.5px')
  await page.getByRole('button', { name: 'Inspect ddc1', exact: true }).press('Enter')
  await expect(panel(page)).toHaveCount(0)
  await tracedWires(page)
})

test('a drag from the assembly bar pans without selecting a port', async ({ page }) => {
  await page.goto(url + '#root/dut')
  const bar = page.getByRole('button', { name: 'Inspect assembled output root/dut.bands' })
  await bar.hover()
  const before = await transform(page)
  const box = (await bar.boundingBox())!
  await page.mouse.down()
  await page.mouse.move(box.x + 40, box.y + 32, { steps: 4 })
  await page.mouse.up()
  await expect.poll(() => transform(page)).not.toBe(before)
  await expect(page.locator('.wb-selected')).toHaveCount(0)
  await bar.dblclick()
  await expect(bar).toHaveAttribute('aria-current', 'true')
})

test('the assembly bar inspects its port and each label inspects just its own wire', async ({ page }) => {
  await page.goto(url)
  const bar = page.getByRole('button', { name: 'Inspect assembled output root/dut.bands' })
  await expect(port(page, 'dut.bands')).toBeVisible()
  await expect(bar).toHaveCount(0)
  await toggle(page, 'Expand dut').click()
  await expect(bar).toBeAttached()
  await fit(page)
  for (const scope of ['root', 'root/dut']) {
    await expect(visibleScope(page)).toHaveAttribute('data-scope', scope)
    await expect(page.locator('.wb-wire circle').first()).toBeVisible()
    for (const id of [11, 12, 13]) {
      await bar.click()
      await expect(port(page, 'dut.bands')).toHaveAttribute('aria-current', 'true')
      await expect(panel(page).locator('ol')).toHaveCount(3)
      await tracedWires(page, 11, 12, 13)
      await page.locator(`[data-hit="wire-${id}"] rect`).click()
      await expect(bar).toHaveAttribute('aria-current', 'false')
      await expect(wire(page, id).locator('..')).toContainClass('wb-selected')
      await expect(panel(page).locator('ol')).toHaveCount(1)
    }
    if (scope === 'root') await page.getByRole('link', { name: 'Open dut' }).click()
  }
})

test('a standalone input ends the trace without inventing a producer', async ({ page }) => {
  await page.route('**/structure.json', (route) => route.fulfill({ json: loadFixture('standalone') }))
  await page.goto(url)
  await port(page, 'ddc1.x').click()
  await expect(panel(page)).toContainText('External input')
  await expect(panel(page).locator('button')).toHaveCount(1)
  await page.getByRole('button', { name: 'Inspect port root.x', exact: true }).click()
  await expect(panel(page)).toContainText('External input')
  await expect(panel(page).locator('button')).toHaveCount(0)
})

test('a hop with no address can still be revealed by expanding its owner', async ({ page }) => {
  const json = JSON.parse(JSON.stringify(loadFixture('ddc')).replaceAll('root/dut', 'root/lone\\ud800'))
  await page.route('**/structure.json', (route) => route.fulfill({ json }))
  await page.goto(url)
  await port(page, 'scope1.x').click()
  await hop(page, 23).click()
  await tracedWires(page, 4, 12, 23)
  await expect(port(page, 'scope1.x')).toHaveAttribute('aria-current', 'true')
  await expect(page).toHaveURL(url)
})

test('a damaged upstream record leaves the last working selection and trace recoverable', async ({ page }) => {
  const damaged = loadFixture('ddc')
  damaged.description.connections[23]!.source.port = 'missing'
  await page.route('**/structure.json', (route) => route.fulfill({ json: damaged }))
  await page.goto(url)
  await port(page, 'scope0.x').click()
  const text = await panel(page).innerText()
  await port(page, 'scope1.x').click()
  await expect(page.getByRole('alert')).toContainText('root/dut/ddc1/fir.missing')
  await page.getByRole('button', { name: 'Back to diagram' }).click()
  await expect(port(page, 'scope0.x')).toHaveAttribute('aria-current', 'true')
  await expect(panel(page)).toHaveText(text, { useInnerText: true })
  await tracedWires(page, 2)
})

test.describe('touch navigation', () => {
  test.use({ hasTouch: true, viewport: { width: 412, height: 839 } })

  test('a crossing wire keeps both clipped paths when a tap reveals the second producer', async ({ page }) => {
    await page.route('**/structure.json', (route) => route.fulfill({ json: loadFixture('crossing') }))
    await page.goto(url)
    await port(page, 'reader.x').tap()
    await page.getByRole('button', { name: 'From root/dut.bands', exact: true }).tap()
    const trace = panel(page)
    await expect(trace.locator('ol')).toHaveCount(2)
    await expect(trace.locator('.wb-trace-rows')).toHaveText([
      '[0:1]', '[1:2]', '[1:2]', '[1:2]', '[1:2]', '[2:3]', '[0:1]', '[0:1]',
    ])
    // The centre of the new row is within double-tap distance of the old one.
    const producer = trace.getByRole('button', { name: /Reveal root\/dut\/ddc1\/fir.y/ })
    await producer.tap({ position: { x: 44, y: 15 } })
    await expect(visibleScope(page)).toHaveAttribute('data-scope', 'root/dut/ddc1')
    await expect(page.locator('#inspector h2')).toHaveText('dut.bands → reader.x')
    await expect(trace.locator('ol')).toHaveCount(2)
  })
})
