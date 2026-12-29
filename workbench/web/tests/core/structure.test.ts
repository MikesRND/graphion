import { describe, expect, test } from 'vitest'
import { readStructure, StructureError } from '../../src/core/structure'
import { FIXTURES, loadFixture } from '../fixtures'

describe('readStructure', () => {
  test.each(FIXTURES)('accepts the exported %s document unchanged', (name) => {
    const raw = loadFixture(name)
    expect(readStructure(raw)).toBe(raw)
  })

  test.each([4, 2, '3', null, undefined])('refuses description schema %j and names both versions', (version) => {
    const raw = structuredClone(loadFixture('time-domain')) as unknown as { description: Record<string, unknown> }
    raw.description.schema_version = version
    expect(() => readStructure(raw)).toThrow(StructureError)
    expect(() => readStructure(raw)).toThrow(`schema 3, and this document uses schema ${JSON.stringify(version)}`)
  })

  test.each([null, 7, 'text', [], {}, { description: [] }])('refuses %j, which has no description', (value) => {
    expect(() => readStructure(value)).toThrow(/no description/)
  })

  test.each([
    ['blocks', (raw: Record<string, any>) => delete raw.description.blocks],
    ['connections', (raw: Record<string, any>) => (raw.description.connections = {})],
    ['sources', (raw: Record<string, any>) => delete raw.sources],
    ['rates', (raw: Record<string, any>) => (raw.rates.ports = [])],
  ])('refuses a version 3 document without usable %s', (part, damage) => {
    const raw = structuredClone(loadFixture('ddc')) as Record<string, any>
    damage(raw)
    expect(() => readStructure(raw)).toThrow(new RegExp(`no .*${part}`))
  })
})
