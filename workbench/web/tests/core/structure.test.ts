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

  // `any` here stands for parsed JSON that each case damages on purpose.
  type Json = Record<string, any>
  test.each([
    ['list of blocks', (raw: Json) => delete raw.description.blocks],
    ['list of connections', (raw: Json) => (raw.description.connections = {})],
    ['sources', (raw: Json) => delete raw.sources],
    ['rates', (raw: Json) => (raw.rates.ports = [])],
    ['Block record 1 .* incomplete', (raw: Json) => delete raw.description.blocks[1].declarations],
    ['Block record 0 .* incomplete', (raw: Json) => (raw.description.blocks[0].path = 7)],
    ['Connection record 2 .* incomplete', (raw: Json) => delete raw.description.connections[2].source.port],
  ])('refuses a version 3 document: %s', (message, damage) => {
    const raw = structuredClone(loadFixture('ddc')) as Json
    damage(raw)
    expect(() => readStructure(raw)).toThrow(StructureError)
    expect(() => readStructure(raw)).toThrow(new RegExp(message))
  })
})
