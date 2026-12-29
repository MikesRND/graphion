import { describe, expect, test } from 'vitest'
import { blockName, projectScope, rangeLabel, ROOT } from '../../src/core/scene'
import { readStructure, StructureError, type StructureDocument } from '../../src/core/structure'
import { block, FIXTURES, loadFixture, ownedConnections, portNames, scopes, type FixtureName } from '../fixtures'

const read = (name: FixtureName) => readStructure(loadFixture(name))
const everyScope = FIXTURES.flatMap((name) => scopes(loadFixture(name)).map((scope) => [name, scope] as const))

describe('projectScope', () => {
  test.each(everyScope)(
    '%s %s shows its children, their ports and its connections in recorded order',
    (name, scope) => {
      const raw = loadFixture(name)
      const scene = projectScope(read(name), scope)
      expect(scene.scope).toBe(scope)
      expect(scene.blocks.map((shown) => shown.path)).toEqual(block(raw, scope).children)
      for (const shown of scene.blocks) {
        expect(shown.inputs).toEqual(portNames(raw, shown.path, 'In'))
        expect(shown.outputs).toEqual(portNames(raw, shown.path, 'Out'))
        expect(shown.definition).toBe(block(raw, shown.path).definition.qualname)
        expect(shown.composite).toBe(block(raw, shown.path).children.length > 0)
      }
      expect(scene.inputs).toEqual(portNames(raw, scope, 'In'))
      expect(scene.outputs).toEqual(portNames(raw, scope, 'Out'))
      expect(
        scene.wires.map(({ source, destination }) => [source.path, source.port, destination.path, destination.port]),
      ).toEqual(
        ownedConnections(raw, scope).map(({ source, destination }) => [
          source.path,
          source.port,
          destination.path,
          destination.port,
        ]),
      )
      expect(new Set(scene.wires.map((wire) => wire.id)).size).toBe(scene.wires.length)
    },
  )

  test('the root scope is the default', () => {
    expect(projectScope(read('ddc'))).toEqual(projectScope(read('ddc'), ROOT))
  })

  test('the DDC root labels the three selections from dut.bands', () => {
    const scene = projectScope(read('ddc'))
    const fromBands = scene.wires.filter((wire) => wire.source.path === 'root/dut')
    expect(fromBands.map((wire) => [wire.source.range, wire.destination.path, wire.destination.range])).toEqual([
      ['[0:2]', 'root/scope0', null],
      ['[2:4]', 'root/scope1', null],
      ['[4:6]', 'root/scope2', null],
    ])
    expect(scene.blocks.find((shown) => shown.path === 'root/dut')).toMatchObject({
      name: 'dut',
      definition: 'MultiChannelDDC',
      composite: true,
      inputs: ['x'],
      outputs: ['bands'],
    })
    expect(scene.blocks.find((shown) => shown.path === 'root/check')?.inputs).toEqual(['psd0', 'psd1', 'psd2'])
  })

  test("inside dut, the scope's own ports end wires and the ranges sit on the assembled output", () => {
    const scene = projectScope(read('ddc'), 'root/dut')
    expect(scene.inputs).toEqual(['x'])
    expect(scene.outputs).toEqual(['bands'])
    expect(scene.wires.filter((wire) => wire.source.path === 'root/dut').map((wire) => wire.destination.path)).toEqual([
      'root/dut/ddc0',
      'root/dut/ddc1',
      'root/dut/ddc2',
    ])
    expect(
      scene.wires
        .filter((wire) => wire.destination.path === 'root/dut')
        .map((wire) => [wire.source.path, wire.source.range, wire.destination.port, wire.destination.range]),
    ).toEqual([
      ['root/dut/ddc0', null, 'bands', '[0:2]'],
      ['root/dut/ddc1', null, 'bands', '[2:4]'],
      ['root/dut/ddc2', null, 'bands', '[4:6]'],
    ])
  })

  test('a block without children gives an empty scene with its own ports', () => {
    const scene = projectScope(read('ddc'), 'root/dut/ddc1/fir')
    expect(scene).toMatchObject({ blocks: [], wires: [], inputs: ['x'], outputs: ['y'] })
  })

  test('an unknown scope is refused', () => {
    expect(() => projectScope(read('ddc'), 'root/missing')).toThrow(StructureError)
  })

  test.each(['source', 'destination'] as const)(
    'a connection whose %s is outside the scope is refused, not dropped',
    (end) => {
      const document = structuredClone(read('ddc')) as StructureDocument
      const connection = document.description.connections.find((candidate) => candidate.owner === ROOT)!
      connection[end] = { path: 'root/dut/ddc0', port: end === 'source' ? 'y' : 'x', channels: null }
      expect(() => projectScope(document)).toThrow(/root\/dut\/ddc0\.[xy], which this scope does not show/)
    },
  )

  test('a connection that reverses a port is refused', () => {
    const document = structuredClone(read('ddc')) as StructureDocument
    const connection = document.description.connections.find((candidate) => candidate.owner === ROOT)!
    connection.source = { path: 'root/scope0', port: 'x', channels: null }
    expect(() => projectScope(document)).toThrow(StructureError)
  })
})

test('blockName undoes the path escaping of a registration name', () => {
  expect(blockName('root')).toBe('root')
  expect(blockName('root/dut/ddc1')).toBe('ddc1')
  expect(blockName('root/a~1b~0c')).toBe('a/b~c')
  expect(blockName('root/x~01')).toBe('x~1')
})

test('rangeLabel writes bounds as a script selects them', () => {
  const resolved = (value: number) => ({ kind: 'resolved', value }) as const
  expect(rangeLabel(null)).toBeNull()
  expect(rangeLabel({ start: resolved(2), stop: resolved(4) })).toBe('[2:4]')
  expect(rangeLabel({ start: resolved(0), stop: { kind: 'symbol', name: 'C' } })).toBe('[0:C]')
  expect(rangeLabel({ start: resolved(0), stop: { kind: 'invalid', type: 'builtins.object' } })).toBe('[0:?]')
})
