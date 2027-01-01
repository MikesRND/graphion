import { describe, expect, test } from 'vitest'
import { blockName, projectScope, ROOT, wireConnection, wireId } from '../../src/core/scene'
import { readStructure, StructureError, type StructureDocument } from '../../src/core/structure'
import { block, FIXTURES, loadFixture, portNames, scopes, type FixtureName } from '../fixtures'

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
      // Only a ranged placement on the scope's own assembled output is an assembly.
      const assembly = ({ path, port, channels }: (typeof raw.description.connections)[number]['destination']) =>
        path === scope && channels !== null && block(raw, scope).storage?.[port] === 'assembled_output'
      expect(scene.wires).toEqual(
        raw.description.connections.flatMap(({ owner, source, destination }, index) =>
          owner === scope ? [{ id: `wire-${index}`, source, destination, assembly: assembly(destination) }] : [],
        ),
      )
    },
  )

  test('assembly follows the recorded role and rows, whatever fills the output', () => {
    const inside = projectScope(read('ddc'), 'root/dut')
    expect(inside.wires.map((wire) => [wire.destination.port, wire.assembly])).toEqual([
      ['x', false],
      ['x', false],
      ['x', false],
      ['bands', true],
      ['bands', true],
      ['bands', true],
    ])
    // Reading rows of that output from outside selects. It assembles nothing.
    expect(projectScope(read('ddc')).wires.some((wire) => wire.assembly)).toBe(false)
    // A branch forwards one whole output, which has another role and no rows.
    expect(projectScope(read('ddc'), 'root/dut/ddc1').wires.some((wire) => wire.assembly)).toBe(false)

    const one = read('ddc')
    const dut = one.description.blocks.find((record) => record.path === 'root/dut')!
    const [kept, ...dropped] = one.description.connections.filter(
      (connection) => connection.owner === 'root/dut' && connection.destination.port === 'bands',
    )
    one.description.connections = one.description.connections.filter((connection) => !dropped.includes(connection))
    expect(projectScope(one, 'root/dut').wires.filter((wire) => wire.assembly).map((wire) => wire.id)).toEqual([
      `wire-${one.description.connections.indexOf(kept!)}`,
    ])
    dut.storage = { ...dut.storage, bands: 'forwarded_output' }
    expect(projectScope(one, 'root/dut').wires.some((wire) => wire.assembly)).toBe(false)
    dut.storage = null
    expect(projectScope(one, 'root/dut').wires.some((wire) => wire.assembly)).toBe(false)
  })

  test('the root scope is the default', () => {
    expect(projectScope(read('ddc'))).toEqual(projectScope(read('ddc'), ROOT))
  })

  test('the DDC root keeps the bounds of the selection feeding scope1', () => {
    const scene = projectScope(read('ddc'))
    const fromBands = scene.wires.filter((wire) => wire.source.path === 'root/dut')
    expect(fromBands[1]).toMatchObject({
      source: {
        port: 'bands',
        channels: { start: { kind: 'resolved', value: 2 }, stop: { kind: 'resolved', value: 4 } },
      },
      destination: { path: 'root/scope1', channels: null },
    })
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
    expect(scene.wires.find((wire) => wire.source.path === 'root/dut/ddc1')).toMatchObject({
      source: { port: 'y', channels: null },
      destination: {
        path: 'root/dut',
        port: 'bands',
        channels: { start: { kind: 'resolved', value: 2 }, stop: { kind: 'resolved', value: 4 } },
      },
    })
  })

  test('a standalone leaf appears once with its own class and ports', () => {
    const document = read('time-domain')
    const tone = document.description.blocks.find((record) => record.path === 'root/tone')!
    document.description.blocks = [{ ...tone, path: ROOT }]
    document.description.connections = []
    expect(projectScope(document)).toEqual({
      scope: ROOT,
      blocks: [{ path: ROOT, name: ROOT, definition: 'Tone', composite: false, inputs: [], outputs: ['y'] }],
      inputs: [],
      outputs: [],
      wires: [],
    })
  })

  test('the interior of a childless block has only its boundary ports', () => {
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

test('single-line names preserve spaces and distinguish literal escapes from controls', () => {
  expect(blockName('root/ A  B ')).toBe(' A  B ')
  expect(blockName('root/a\nb\r\t')).toBe('a\\nb\\r\\t')
  expect(blockName('root/a\\nb')).toBe('a\\\\nb')
  expect(blockName('root/\0\x1f\x7f\x85\u2028\u2029')).toBe('\\u0000\\u001f\\u007f\\u0085\\u2028\\u2029')
})

describe('wire ids', () => {
  test.each(FIXTURES)('%s: every connection has an id that leads back to it', (name) => {
    const document = read(name)
    document.description.connections.forEach((_, index) => {
      expect(wireConnection(document, wireId(index))).toBe(index)
    })
    expect(wireConnection(document, wireId(document.description.connections.length))).toBeNull()
  })

  test.each([
    ['wire-'],
    ['wire-01'],
    ['wire--1'],
    ['wire-1.5'],
    ['wire-1e0'],
    [' wire-1'],
    ['wire-1 '],
    ['1'],
    [1],
    [null],
  ])('%j names no connection', (id) => {
    expect(wireConnection(read('ddc'), id)).toBeNull()
  })
})
