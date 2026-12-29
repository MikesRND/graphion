// Exercise navigation through the launched page, including real browser history.
import { expect, test, type Page } from '@playwright/test'
import { block, loadFixture, ownedConnections } from '../fixtures'
import { workbenchUrl } from './launchers'

const url = workbenchUrl('ddc')
const model = loadFixture('ddc')
const open = (page: Page, name: string) => page.getByRole('link', { name: `Open ${name}`, exact: true })
const hierarchy = (page: Page) => page.getByRole('navigation', { name: 'Block hierarchy' })
const viewport = (page: Page) => page.locator('.react-flow__viewport').evaluate((view) => view.style.transform)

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

async function expectScope(page: Page, path: string) {
  const diagram = page.locator('[data-scope]')
  await expect(diagram).toHaveAttribute('data-scope', path)
  await expect(hierarchy(page).getByRole('listitem')).toHaveText(path.split('/'))
  await expect(hierarchy(page).locator('[aria-current="page"]')).toHaveText(path.split('/').at(-1)!)
  await expect(diagram.locator('[data-kind="block"] .wb-title')).toHaveText(
    block(model, path).children.map((child) => child.split('/').at(-1)!),
  )
  await expect(diagram.locator('path[data-wire]')).toHaveCount(ownedConnections(model, path).length)
}

test('follow composite links and breadcrumbs in one snapshot, leaving leaf blocks and ports inert', async ({ page }) => {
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
  await expect(page.locator('[data-label]')).toHaveText(['all → [0:2]', 'all → [2:4]', 'all → [4:6]'])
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
  for (const node of await page.locator('[data-node]').all()) await expect(node).toBeInViewport({ ratio: 1 })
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

test('a broken inner scope reports the bad connection and leaves a way back', async ({ page }) => {
  const damaged = loadFixture('ddc')
  const connection = ownedConnections(damaged, 'root/dut')[0]!
  connection.source.port = 'missing'
  await page.route('**/structure.json', (route) => route.fulfill({ json: damaged }))
  await page.goto(url)
  await expectScope(page, 'root')
  await open(page, 'dut').click()
  await expect(page.getByRole('alert')).toContainText(`${connection.source.path}.missing`)
  await expect(page.getByRole('main')).toBeHidden()
  await hierarchy(page).getByRole('link', { name: 'root' }).click()
  await expectScope(page, 'root')
  await expect(open(page, 'dut')).toBeInViewport()
  await expect(page.getByRole('alert')).toBeHidden()
})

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
  const current = hierarchy(page).locator('[aria-current]')
  await expect(current).toBeInViewport({ ratio: 1 })
  await expect(page.locator('[data-kind="block"] .wb-title')).toHaveText('tone')
  await page.setViewportSize({ width: 900, height: 480 })
  await expect(hierarchy(page).getByRole('link', { name: 'root' })).toBeInViewport({ ratio: 1 })
  await page.setViewportSize({ width: 375, height: 480 })
  await expect(current).toBeInViewport({ ratio: 1 })
})
