// Every scene of the readability review, in the launched page: the four topologies as
// they open and the DDC expanded and entered. Each must pass the same rules, and each
// leaves a screenshot for the review.
import { expect, test } from '@playwright/test'
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { loadFixture } from '../fixtures'
import { expectDrawn, readabilityProblems, settled } from './geometry'
import { TOPOLOGIES, workbenchUrl } from './launchers'

/** Beside the other browser results, which Playwright clears at the start of a run. */
const REVIEW = fileURLToPath(new URL('./results/review/', import.meta.url))

const DUT = 'root/dut'
const BRANCHES = [`${DUT}/ddc0`, `${DUT}/ddc1`, `${DUT}/ddc2`]
const SCENES = [
  ...TOPOLOGIES.map((model) => ({ name: model, model, scope: 'root', expanded: [] as string[] })),
  { name: 'ddc-dut-expanded', model: 'ddc', scope: 'root', expanded: [DUT] },
  { name: 'ddc-branch-expanded', model: 'ddc', scope: 'root', expanded: [DUT, BRANCHES[1]!] },
  { name: 'ddc-all-expanded', model: 'ddc', scope: 'root', expanded: [DUT, ...BRANCHES] },
  { name: 'ddc-dut-entered', model: 'ddc', scope: DUT, expanded: [] },
  { name: 'ddc-dut-entered-branch-expanded', model: 'ddc', scope: DUT, expanded: [BRANCHES[1]!] },
  { name: 'ddc-branch-entered', model: 'ddc', scope: BRANCHES[1]!, expanded: [] },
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
