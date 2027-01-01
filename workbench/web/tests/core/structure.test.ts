import { describe, expect, test } from 'vitest'
import { readStructure, StructureError, type Dimension } from '../../src/core/structure'
import { FIXTURES, loadFixture } from '../fixtures'

describe('readStructure', () => {
  test.each(FIXTURES)('accepts the exported %s document unchanged', (name) => {
    const raw = loadFixture(name)
    expect(readStructure(raw).workbench_version).toBe(1)
    expect(readStructure(raw)).toBe(raw)
  })

  test.each([0, 2, '1', null, undefined])('refuses Workbench version %j even with description schema 3', (version) => {
    const raw = { ...loadFixture('time-domain'), workbench_version: version }
    expect(() => readStructure(raw)).toThrow(/reads structure version 1/)
  })

  test('the DDC declares bands as 3 * C by N / 16', () => {
    const { description } = readStructure(loadFixture('ddc'))
    const dut = description.blocks.find((block) => block.path === 'root/dut')
    const bands = dut?.declarations.find((declaration) => declaration.name === 'bands')
    // Check both the TypeScript operands and the records the exporter actually writes.
    expect(bands?.declared_shape).toEqual([
      {
        kind: 'expression',
        operator: 'multiply',
        left: { kind: 'fraction', numerator: 3, denominator: 1 },
        right: { kind: 'symbol', name: 'C' },
      },
      {
        kind: 'expression',
        operator: 'divide',
        left: { kind: 'symbol', name: 'N' },
        right: { kind: 'fraction', numerator: 16, denominator: 1 },
      },
    ] satisfies Dimension[])
  })

  test.each(['source', 'destination'] as const)('requires explicit %s channels, even for a whole port', (end) => {
    const raw = loadFixture('ddc')
    const index = raw.description.connections.findIndex((wire) => wire.destination.path === 'root/scope1')
    const wire = raw.description.connections[index]!
    Reflect.deleteProperty(wire[end], 'channels')
    expect(() => readStructure(raw)).toThrow(`Connection record ${index} has invalid ${end} channels`)
  })

  const resolved = (value: unknown) => ({ kind: 'resolved', value })
  test.each([
    false,
    {},
    { start: resolved(0) },
    { stop: resolved(4) },
    { start: resolved(0), stop: resolved('four') },
    { start: { kind: 'symbol', name: 'C' }, stop: resolved(4) },
    { start: resolved(-1), stop: resolved(4) },
    { start: resolved(0), stop: resolved(1.5) },
    { start: resolved(0), stop: resolved(Number.MAX_SAFE_INTEGER + 1) },
    { start: resolved(4), stop: resolved(4) },
    { start: resolved(4), stop: resolved(2) },
  ])('refuses malformed channel bounds %j', (channels) => {
    const raw = loadFixture('ddc')
    raw.description.connections[0]!.destination.channels = channels
    expect(() => readStructure(raw)).toThrow(StructureError)
    expect(() => readStructure(raw)).toThrow('Connection record 0 has invalid destination channels')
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
    ['Block record 3 .* incomplete', (raw: Json) => delete raw.description.blocks[3].definition.module],
    ['Block record 2 .* incomplete', (raw: Json) => delete raw.description.blocks[2].parameters],
    ['Block record 2 .* incomplete', (raw: Json) => (raw.description.blocks[2].parameters = [])],
    ['Block record 4 .* incomplete', (raw: Json) => delete raw.description.blocks[4].declarations[0].kind],
    ['Block record 4 .* incomplete', (raw: Json) => (raw.description.blocks[4].declarations[1].value_type = 'Array')],
    ['Block record 0 .* incomplete', (raw: Json) => (raw.description.blocks[0].context.dtype = null)],
    ['Block record 0 .* incomplete', (raw: Json) => delete raw.description.blocks[0].context.rate_exact.denominator],
    ['Unresolved record 0 .* incomplete', (raw: Json) => (raw.description.unresolved = [null])],
    [
      'Unresolved record 0 .* incomplete',
      (raw: Json) => (raw.description.unresolved = [{ path: 'root', declaration: null, fact: 'topology' }]),
    ],
    [
      'Unresolved record 1 .* incomplete',
      (raw: Json) => {
        raw.description.unresolved = [
          { path: 'root', declaration: null, fact: 'topology', reason: 'Open.' },
          { path: 'root' },
        ]
      },
    ],
    ['Connection record 2 .* incomplete', (raw: Json) => delete raw.description.connections[2].source.port],
  ])('refuses a version 3 document: %s', (message, damage) => {
    const raw = structuredClone(loadFixture('ddc')) as Json
    damage(raw)
    expect(() => readStructure(raw)).toThrow(StructureError)
    expect(() => readStructure(raw)).toThrow(new RegExp(message))
  })
})
