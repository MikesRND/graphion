// Every scene of the readability review, in the launched page: the four topologies as
// they open and the DDC expanded and entered. Each must pass the same rules, and each
// leaves a screenshot for the review.
import { expect, test } from '@playwright/test'
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { loadFixture } from '../fixtures'
import { expectDrawn, read, readabilityProblems, settled, wiresAt } from './geometry'
import { TOPOLOGIES, workbenchUrl } from './launchers'

/** Beside the other browser results, which Playwright clears at the start of a run. */
const REVIEW = fileURLToPath(new URL('./results/review/', import.meta.url))

const DUT = 'root/dut'
const BRANCHES = [`${DUT}/ddc0`, `${DUT}/ddc1`, `${DUT}/ddc2`]
// Visit every subset both inside the composite and in the surrounding diagram.
const subsets = Array.from({ length: 2 ** BRANCHES.length }, (_, mask) =>
  BRANCHES.filter((_, index) => mask & (1 << index)),
)
const SCENES = [
  ...TOPOLOGIES.map((model) => ({ name: model, model, scope: 'root', expanded: [] as string[] })),
  ...subsets.flatMap((paths) => {
    const suffix = paths.map((path) => '-' + path.split('/').at(-1)).join('')
    return [
      { name: 'ddc-expanded' + suffix, model: 'ddc', scope: 'root', expanded: [DUT, ...paths] },
      { name: 'ddc-entered' + suffix, model: 'ddc', scope: DUT, expanded: paths },
    ] as const
  }),
  ...BRANCHES.map((scope) => ({ name: scope.split('/').at(-1) + '-entered', model: 'ddc' as const, scope, expanded: [] })),
] as const

// The size the review compares screenshots at.
test.use({ viewport: { width: 1360, height: 768 } })

for (const { name, model, ...scene } of SCENES) {
  test(`${name}: every name and range label is whole, in the clear and where it belongs`, async ({ page }) => {
    const problems: string[] = []
    page.on('pageerror', (error) => problems.push(error.message))
    page.on('console', (message) => {
      if (message.type() === 'error' || message.type() === 'warning') problems.push(message.text())
    })
    const structure = loadFixture(model)
    await page.goto(`${workbenchUrl(model)}#${scene.scope}`)
    await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', scene.scope)
    // Parents come first in each list. Fit after each step keeps the next control in view.
    for (const path of scene.expanded) {
      const disclosure = page.locator(`[data-node="${path}"] .wb-disclosure`)
      await disclosure.click()
      await expect(disclosure).toHaveAttribute('aria-expanded', 'true')
      await page.getByRole('button', { name: 'Fit view' }).click()
    }

    const drawn = await settled(page, structure, scene)
    expectDrawn(drawn, structure, scene)
    expect(readabilityProblems(drawn, structure, scene)).toEqual([])
    expect(problems, 'the page reported no error or warning').toEqual([])

    // Leave no hover on the Fit button.
    await page.mouse.move(0, 0)
    mkdirSync(REVIEW, { recursive: true })
    await page.screenshot({ path: `${REVIEW}${name}.png` })
  })
}

test('the same labels stay on their wires above unit zoom', async ({ page }) => {
  const structure = loadFixture('ddc')
  const scene = { scope: DUT, expanded: [] }
  await page.goto(workbenchUrl('ddc') + '#' + DUT)
  const fitted = await settled(page, structure, scene)
  await page.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(async () => (await read(page.mainFrame())).zoom).toBeGreaterThan(Math.max(fitted.zoom, 1))
  expect(readabilityProblems(await read(page.mainFrame()), structure, scene)).toEqual([])
})

test('small diagrams fit at most 125%, including after a manual zoom', async ({ page }) => {
  const structure = loadFixture('time-domain')
  await page.goto(workbenchUrl('time-domain'))
  expect((await settled(page, structure)).zoom).toBeCloseTo(1.25)
  await page.getByRole('button', { name: /zoom in/i }).click()
  await expect.poll(async () => (await read(page.mainFrame())).zoom).toBeGreaterThan(1.25)
  await page.getByRole('button', { name: 'Fit view' }).click()
  await expect.poll(async () => (await read(page.mainFrame())).zoom).toBeCloseTo(1.25)
})

test('distinct registration names stay on one line throughout navigation', async ({ page }) => {
  const structure = loadFixture('names')
  await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
  await page.goto(workbenchUrl('time-domain'))
  await expect(page.locator('.wb-title')).toHaveCount(4)
  const drawn = await settled(page, structure)
  expectDrawn(drawn, structure)
  expect(readabilityProblems(drawn, structure)).toEqual([])
  const name = 'line\\nbreak\\t A  B'
  expect(await page.locator('.wb-title').allTextContents()).toEqual([name, 'line\\\\nbreak\\\\t A  B', 'A B', 'A  B'])
  const titles = drawn.texts.filter((text) => text.role === 'title')
  expect(titles[3]!.width).toBeGreaterThan(titles[2]!.width)
  mkdirSync(REVIEW, { recursive: true })
  await page.screenshot({ path: REVIEW + 'names.png' })
  await page.locator('.wb-open').first().click()
  await expect(page.locator('[data-scope]')).toHaveAttribute('data-scope', 'root/line\nbreak\t A  B')
  const current = page.locator('nav [aria-current]')
  expect(await current.textContent()).toBe(name)
  expect(await page.locator('title').first().textContent()).toContain(name)
  await current.click()
  await expect(page.locator('#inspector h2')).toBeVisible()
  expect(await page.locator('#inspector h2').textContent()).toBe(name)
})

for (const view of ['expanded', 'entered'] as const) {
  test(`chained bank ${view}: the four-way join is marked once`, async ({ page }) => {
    const structure = loadFixture('chained-bank')
    await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
    const bank = 'root/bank'
    const scene = view === 'expanded' ? { scope: 'root', expanded: [bank] } : { scope: bank, expanded: [] }
    await page.goto(workbenchUrl('ddc') + '#' + scene.scope)
    if (view === 'expanded') {
      const toggle = page.locator(`[data-node="${bank}"] .wb-disclosure`)
      await toggle.click()
      await expect(toggle).toHaveAttribute('aria-expanded', 'true')
      await page.getByRole('button', { name: 'Fit view' }).click()
    }
    await page.mouse.move(0, 0)
    const drawn = await settled(page, structure, scene)
    expectDrawn(drawn, structure, scene)
    expect(readabilityProblems(drawn, structure, scene)).toEqual([])
    // Ignore fan-out dots. Only the expanded view has a dot where three writers meet before the bar.
    const joins = drawn.wires.flatMap((wire) => wire.junctions)
      .map((dot) => wiresAt(drawn, dot).filter((w) => w.destination[1] === 'bands'))
      .filter((routes) => routes.length > 1)
    expect(joins.map((routes) => routes.map((wire) => wire.source[0]).sort()))
      .toEqual(view === 'expanded' ? [[bank + '/w0', bank + '/w1', bank + '/w3']] : [])
    mkdirSync(REVIEW, { recursive: true })
    await page.screenshot({ path: `${REVIEW}chained-bank-${view}.png` })
  })
}

for (const fixture of ['bank-1', 'bank-5', 'bank-8', 'middle-band'] as const) {
  test(`${fixture}: the assembly stays clear and selection follows the recorded rows`, async ({ page }) => {
    const structure = loadFixture(fixture)
    await page.route('**/structure.json', (route) => route.fulfill({ json: structure }))
    const path = fixture === 'middle-band' ? DUT : 'root/bank'
    await page.goto(workbenchUrl('ddc'))
    const toggle = page.locator(`[data-node="${path}"] .wb-disclosure`)
    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-expanded', 'true')
    await page.getByRole('button', { name: 'Fit view' }).click()
    await page.mouse.move(0, 0)
    const scene = { scope: 'root', expanded: [path] }
    const drawn = await settled(page, structure, scene)
    expectDrawn(drawn, structure, scene)
    expect(readabilityProblems(drawn, structure, scene)).toEqual([])
    mkdirSync(REVIEW, { recursive: true })
    await page.screenshot({ path: REVIEW + fixture + '.png' })
    if (fixture === 'bank-1') return
    const bar = page.getByRole('button', { name: `Inspect assembled output ${path}.bands` })
    await bar.click()
    await expect(bar).toHaveAttribute('aria-current', 'true')
    const trace = page.getByRole('region', { name: 'Upstream trace' })
    await expect(trace.locator('ol')).toHaveCount(fixture === 'middle-band' ? 3 : Number(fixture.slice(5)))
    if (fixture === 'middle-band') {
      await page.getByRole('button', { name: 'Inspect port root/scope1.x', exact: true }).click()
      await expect(trace.locator('ol')).toHaveCount(1)
      await expect(trace).toContainText('root/dut/ddc1.y')
      await expect(page.locator('.wb-wire.wb-traced [data-label]')).toHaveCount(2)
      expect((await page.locator('.wb-wire.wb-traced [data-label]').allTextContents()).sort())
        .toEqual(['[2:4]', '→ [2:4]'])
    }
    await page.mouse.move(0, 0)
    await page.screenshot({ path: REVIEW + fixture + '-selected.png' })
  })
}
