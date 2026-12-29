import { expect, test } from 'vitest'
import { scopeHref, scopeLink, scopeTrail } from '../../src/core/navigation'
import { blockName } from '../../src/core/scene'
import { readStructure } from '../../src/core/structure'
import { block, loadFixture, scopes } from '../fixtures'

const raw = loadFixture('ddc')
const structure = readStructure(raw)

test('every DDC composite has a link back to exactly its ancestors and itself', () => {
  expect(scopeTrail(structure, '')).toEqual(['root'])
  for (const path of scopes(raw)) {
    const trail = scopeTrail(structure, scopeHref(path))!
    expect(trail[0]).toBe('root')
    expect(trail.at(-1)).toBe(path)
    trail.slice(1).forEach((child, index) => expect(block(raw, trail[index]!).children).toContain(child))
  }
})

test('address escaping and registration name escaping are independent', () => {
  const model = loadFixture('ddc')
  const path = 'root/a~1b~0c #Δ%20'
  block(model, 'root').children = [path]
  block(model, 'root/dut').path = path
  const href = scopeHref(path)
  expect(href).toBe('#root/a~1b~0c%20%23%CE%94%2520')
  expect(scopeTrail(readStructure(model), href)?.map(blockName)).toEqual(['root', 'a/b~c #Δ%20'])
})

test.each(['#other', '#root/missing', '#root/stim', '#root/dut/ddc1/fir', '#root/%zz'])(
  'refuse an unknown scope, a leaf or a malformed link %s',
  (hash) => expect(scopeTrail(structure, hash)).toBeNull(),
)

test('a block record alone cannot make a path reachable', () => {
  const model = loadFixture('ddc')
  block(model, 'root').children = []
  expect(scopeTrail(readStructure(model), '#root/dut/ddc1')).toBeNull()
})

test('a name that is not well-formed Unicode has no link, and every other block has its address', () => {
  expect(scopeLink('root/lone\ud800')).toBeNull()
  expect(scopeLink('root/pair\ud83d\ude00')).toBe(scopeHref('root/pair\ud83d\ude00'))
  for (const path of scopes(raw)) expect(scopeLink(path)).toBe(scopeHref(path))
})
