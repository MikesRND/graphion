// The page a user opens: the production build, served by `python -m workbench`.
import { expect, test } from '@playwright/test'
import { block, loadFixture, ownedConnections } from '../fixtures'
import { workbenchUrl } from './launchers'

const WORKBENCH = workbenchUrl('time-domain')

test('the launcher serves a page that draws the model under its own content policy', async ({ page }) => {
  const problems: string[] = []
  page.on('pageerror', (error) => problems.push(error.message))
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') problems.push(message.text())
  })
  const structure = loadFixture('time-domain')

  const response = await page.goto(WORKBENCH)
  expect(response!.headers()['content-security-policy']).toContain("script-src 'self'")
  await expect(page.locator('[data-node]')).toHaveCount(block(structure, 'root').children.length)
  await expect(page.locator('path[data-wire]')).toHaveCount(ownedConnections(structure, 'root').length)
  await expect(page).toHaveTitle('root · TimeDomain · Graphion Workbench')
  await expect(page.getByRole('status')).toBeHidden()
  await expect(page.locator('[data-node="root/filter"]')).toBeInViewport({ ratio: 1 })
  expect(problems).toEqual([])
})

test('a standalone leaf shows its class and ports on a single block', async ({ page }) => {
  const structure = loadFixture('time-domain')
  structure.description.blocks = [{ ...block(structure, 'root/tone'), path: 'root' }]
  structure.description.connections = []
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(WORKBENCH)
  await expect(page.locator('[data-node]')).toHaveCount(1)
  const leaf = page.locator('[data-node="root"][data-kind="block"]')
  await expect(leaf.locator('.wb-subtitle')).toHaveText('Tone')
  await expect(leaf.locator('[data-port="y"]')).toBeVisible()
  await expect(page.locator('path[data-wire]')).toHaveCount(0)
})

test('an unversioned snapshot calls for a matching export and page', async ({ page }) => {
  const structure = loadFixture('time-domain')
  Reflect.deleteProperty(structure, 'workbench_version')
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(WORKBENCH)
  await expect(page.getByRole('alert')).toContainText('this document has no version')
  await expect(page.locator('[data-node]')).toHaveCount(0)
})

test('the page refuses a description schema it does not know and says so', async ({ page }) => {
  await page.route('**/structure.json', (route) =>
    route.fulfill({ json: { workbench_version: 1, description: { schema_version: 4 }, sources: {}, rates: {} } }),
  )
  await page.goto(WORKBENCH)
  await expect(page.getByRole('alert')).toHaveText(
    'This Workbench reads Graphion description schema 3, and this document uses schema 4.',
  )
  await expect(page.locator('[data-node]')).toHaveCount(0)
})

test('the page reports a structure document it cannot fetch', async ({ page }) => {
  await page.route('**/structure.json', (route) => route.fulfill({ status: 404, body: '' }))
  await page.goto(WORKBENCH)
  const alert = page.getByRole('alert')
  await expect(alert).toContainText('answered 404')
  // The message stands in the middle of the page, where the diagram would have been.
  const { x, y, width, height } = (await alert.boundingBox())!
  const window = page.viewportSize()!
  expect(Math.abs(x + width / 2 - window.width / 2)).toBeLessThan(2)
  expect(Math.abs(y + height / 2 - window.height / 2)).toBeLessThan(40)
  await expect(alert).toHaveCSS('text-align', 'center')
})
