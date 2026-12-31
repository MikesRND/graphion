import { describe, expect, test } from 'vitest'
import { wireId } from '../../src/core/scene'
import { readStructure, type SourceRecord } from '../../src/core/structure'
import { trace, type TraceChain } from '../../src/core/trace'
import { loadFixture, TRACE_FIXTURES } from '../fixtures'

function terminal(chain: TraceChain): SourceRecord {
  const { path, port, rows } = chain.hops.at(-1)?.source ?? chain.start
  return { path, port, channels: chain.start.rows, source_channels: rows }
}

describe('backward tracing', () => {
  test.each(TRACE_FIXTURES)('%s agrees with Python on every port, including both row coordinates', (name) => {
    const model = readStructure(loadFixture(name))
    // Only the test can see the answer. The actual walk uses the description.
    const expected = model.sources.ports
    model.sources.ports = {}
    for (const { path, declarations } of model.description.blocks) {
      for (const { name: port, kind } of declarations) {
        if (kind !== 'In' && kind !== 'Out') continue
        const chains = trace(model, { kind: 'port', path, port })
        expect(chains.map(terminal), path + '.' + port).toStrictEqual(expected[path]![port])
        expect(JSON.parse(JSON.stringify(chains))).toStrictEqual(chains)
      }
    }
  })

  test.each(TRACE_FIXTURES)('%s starts each wire trace at just that wire and follows recorded endpoints', (name) => {
    const model = readStructure(loadFixture(name))
    model.description.connections.forEach(({ destination }, index) => {
      const id = wireId(index)
      const chains = trace(model, { kind: 'wire', id })
      const throughPort = trace(model, { kind: 'port', path: destination.path, port: destination.port })
      expect(chains.length).toBeGreaterThan(0)
      expect(chains).toStrictEqual(throughPort.filter((chain) => chain.hops[0]?.id === id))
      for (const { start, hops } of chains) {
        let at = start
        for (const hop of hops) {
          const connection = model.description.connections[Number(hop.id.slice(5))]!
          expect(hop.owner).toBe(connection.owner)
          expect(connection.destination).toMatchObject({ path: at.path, port: at.port })
          at = hop.source
          expect(connection.source).toMatchObject({ path: at.path, port: at.port })
        }
      }
    })
  })

  test('the middle reader and its wire stop at the FIR output, without traversing the filter', () => {
    const model = readStructure(loadFixture('ddc'))
    const selection = trace(model, { kind: 'port', path: 'root/scope1', port: 'x' })
    expect(trace(model, { kind: 'wire', id: 'wire-4' })).toStrictEqual(selection)
    expect(selection).toStrictEqual([{
      start: { path: 'root/scope1', port: 'x', rows: null },
      hops: [
        { id: 'wire-4', owner: 'root', source: { path: 'root/dut', port: 'bands', rows: [2, 4] } },
        { id: 'wire-12', owner: 'root/dut', source: { path: 'root/dut/ddc1', port: 'y', rows: null } },
        { id: 'wire-23', owner: 'root/dut/ddc1', source: { path: 'root/dut/ddc1/fir', port: 'y', rows: null } },
      ],
      terminal: 'Producer',
    }])
    const contribution = trace(model, { kind: 'wire', id: 'wire-12' })
    expect(contribution.map(terminal)).toEqual([model.sources.ports['root/dut']!.bands![1]])
  })

  test('a wire crossing an assembly clips every intermediate hop and sorts by queried rows', () => {
    const model = readStructure(loadFixture('crossing'))
    const connections = model.description.connections.reverse()
    const id = wireId(connections.findIndex((wire) => wire.destination.path === 'root/reader'))
    const traceOfWire = trace(model, { kind: 'wire', id })
    expect(traceOfWire.map(terminal)).toEqual(model.sources.ports['root/reader']!.x)
    expect(traceOfWire.map(({ start, hops }) => [start.rows, ...hops.map((hop) => hop.source.rows)])).toEqual([
      [[0, 1], [1, 2], [1, 2], [1, 2]],
      [[1, 2], [2, 3], [0, 1], [0, 1]],
    ])
  })

  test('the exported root input is an external terminal, even when the input itself is selected', () => {
    const model = readStructure(loadFixture('standalone'))
    const direct = trace(model, { kind: 'port', path: 'root', port: 'x' })
    expect(direct).toEqual([{ start: { path: 'root', port: 'x', rows: null }, hops: [], terminal: 'External input' }])
    expect(trace(model, { kind: 'port', path: 'root/ddc1/tune', port: 'x' })[0]?.terminal).toBe('External input')
    expect(trace(model, { kind: 'block', path: 'root' })).toEqual([])
    expect(trace(model, null)).toEqual([])
    expect(trace(model, { kind: 'wire', id: 'wire-999' })).toEqual([])
  })

  test('an assembly nested in another splits the middle slot in the original coordinates', () => {
    const model = readStructure(loadFixture('ddc'))
    const { blocks, connections } = model.description
    const branch = blocks.find((b) => b.path === 'root/dut/ddc1')!
    const fir = blocks.find((b) => b.path === branch.path + '/fir')!
    const output = fir.declarations.find((d) => d.name === 'y')!
    output.shape![0] = { kind: 'resolved', value: 1 }
    // Two one-row outputs now supply the original two-row slot.
    const second = branch.path + '/second'
    blocks.push({ ...fir, path: second, declarations: [output] })
    branch.children.push(second)
    const rows = (start: number, stop: number) => ({
      start: { kind: 'resolved', value: start }, stop: { kind: 'resolved', value: stop },
    } as const)
    const slot = connections.find((c) => c.owner === branch.path && c.destination.path === branch.path)!
    slot.destination.channels = rows(0, 1)
    connections.push({
      owner: branch.path,
      source: { ...slot.source, path: second },
      destination: { ...slot.destination, channels: rows(1, 2) },
    })
    const all = trace(model, { kind: 'port', path: 'root/dut', port: 'bands' })
    expect(all.map((chain) => chain.start.rows)).toEqual([[0, 2], [2, 3], [3, 4], [4, 6]])
    const middle = trace(model, { kind: 'port', path: 'root/scope1', port: 'x' })
    expect(middle.map(terminal)).toEqual([
      { path: fir.path, port: 'y', channels: [0, 1], source_channels: null },
      { path: second, port: 'y', channels: [1, 2], source_channels: null },
    ])
  })

  test('a malformed loop in the forwarding records cannot recurse forever', () => {
    const model = readStructure(loadFixture('ddc'))
    const wire = model.description.connections[0]!
    wire.source = wire.destination
    expect(() => trace(model, { kind: 'wire', id: 'wire-0' })).toThrow('Circular forwarding')
  })

  test('a selection cannot silently read past the recorded source slice', () => {
    const model = readStructure(loadFixture('ddc'))
    const source = model.description.connections[4]!.source
    source.channels = { start: { kind: 'resolved', value: 2 }, stop: { kind: 'resolved', value: 3 } }
    expect(() => trace(model, { kind: 'wire', id: 'wire-4' })).toThrow('Inconsistent channel ranges')
  })
})
