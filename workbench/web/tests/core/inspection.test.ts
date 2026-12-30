import { describe, expect, test } from 'vitest'
import { inspect, type Fact, type Inspection } from '../../src/core/inspection'
import { readStructure, type StructureDocument } from '../../src/core/structure'
import type { Selection } from '../../src/core/workspace'
import { FIXTURES, loadFixture, type FixtureName } from '../fixtures'

const read = (name: FixtureName) => readStructure(loadFixture(name))

function facts(inspection: Inspection | null, title: string): Fact[] {
  const group = inspection?.groups.find((candidate) => candidate.title === title)
  if (!group) throw new Error(`No ${title} group`)
  return group.facts
}
const fact = (inspection: Inspection | null, title: string, label: string) =>
  facts(inspection, title).find((candidate) => candidate.label === label)
const titles = (inspection: Inspection | null) => inspection?.groups.map((group) => group.title)

describe('a block', () => {
  const ddc = read('ddc')

  test('a leaf shows its path, definition, context, Control default, ports and State', () => {
    expect(inspect(ddc, { kind: 'block', path: 'root/dut/ddc1/tune' })).toStrictEqual({
      selection: { kind: 'block', path: 'root/dut/ddc1/tune' },
      title: 'tune',
      subtitle: 'Tuner',
      composite: null,
      groups: [
        {
          title: 'Block',
          facts: [
            { label: 'Path', value: 'root/dut/ddc1/tune' },
            { label: 'Definition', value: 'examples.blocks.tuner.Tuner' },
          ],
        },
        {
          title: 'Context',
          facts: [
            { label: 'rate', value: '1,024,000 Hz' },
            { label: 'n', value: '4096' },
            { label: 'channels', value: '2' },
            { label: 'dtype', value: '<f8' },
            { label: 'xp', value: 'numpy' },
          ],
        },
        { title: 'Controls', facts: [{ label: 'freq', value: 'required', note: 'float' }] },
        {
          title: 'Inputs',
          facts: [
            {
              label: 'x',
              value: '<f8 (2, 4096)',
              note: 'connected_input',
              select: { kind: 'port', path: 'root/dut/ddc1/tune', port: 'x' },
            },
          ],
        },
        {
          title: 'Outputs',
          facts: [
            {
              label: 'y',
              value: '<c16 (2, 4096)',
              note: 'direct_output',
              select: { kind: 'port', path: 'root/dut/ddc1/tune', port: 'y' },
            },
          ],
        },
        { title: 'State', facts: [{ label: 'phase', value: 'float', note: 'scalar_state · default 0' }] },
      ],
    })
  })

  test('Params show their current values with their types, and array State its dtype and shape', () => {
    const fir = inspect(ddc, { kind: 'block', path: 'root/dut/ddc1/fir' })
    expect(facts(fir, 'Params')).toStrictEqual([
      { label: 'taps', value: '<f8 array (101,)', note: 'Array' },
      { label: 'factor', value: '4', note: 'int' },
      { label: 'phase', value: '0', note: 'int' },
    ])
    expect(facts(fir, 'State')).toStrictEqual([
      { label: 'history', value: '<c16 (2, 100)', note: 'array_state · default 0' },
    ])
    // The decimated rate is the block's own context, not the root's.
    expect(fact(fir, 'Context', 'rate')?.value).toBe('256,000 Hz')
    expect(titles(fir)).toEqual(['Block', 'Context', 'Params', 'Inputs', 'Outputs', 'State'])
  })

  test('a Control shows its declared default and never a current value', () => {
    const scope = inspect(ddc, { kind: 'block', path: 'root/scope1' })
    expect(facts(scope, 'Controls')).toStrictEqual([{ label: 'avg', value: 'default 0.9', note: 'float' }])
  })

  test('a composite can be opened, and a value the description does not carry is named by its type', () => {
    const dut = inspect(ddc, { kind: 'block', path: 'root/dut' })
    expect(dut).toMatchObject({ title: 'dut', subtitle: 'MultiChannelDDC', composite: 'root/dut' })
    expect(facts(dut, 'Params')).toStrictEqual([{ label: 'freqs', value: 'opaque builtins.tuple', note: 'tuple' }])
    expect(facts(dut, 'Outputs')[0]).toMatchObject({ value: '<c16 (6, 256)', note: 'assembled_output' })
    const root = inspect(read('ber-bpsk'), { kind: 'block', path: 'root' })
    expect(root).toMatchObject({ title: 'root', subtitle: 'BerTestbench', composite: 'root' })
    expect(fact(root, 'Params', 'snr_db')).toStrictEqual({ label: 'snr_db', value: 'None', note: 'object' })
    expect(fact(root, 'Params', 'seed')?.value).toBe('opaque numpy.random.bit_generator.SeedSequence')
    const prbs = inspect(read('ber-bpsk'), { kind: 'block', path: 'root/prbs' })
    expect(fact(prbs, 'Params', 'invert')).toStrictEqual({ label: 'invert', value: 'False', note: 'bool' })
    const viewer = inspect(read('ber-qpsk-viewer'), { kind: 'block', path: 'root/viewer' })
    expect(fact(viewer, 'State', 'history')?.note).toBe('array_state · default nan')
  })

  test.each(FIXTURES)('%s: every block reports its own records', (name) => {
    const structure = read(name)
    for (const block of structure.description.blocks) {
      const inspection = inspect(structure, { kind: 'block', path: block.path })
      expect(fact(inspection, 'Block', 'Path')?.value).toBe(block.path)
      expect(fact(inspection, 'Block', 'Definition')?.value).toBe(
        `${block.definition.module}.${block.definition.qualname}`,
      )
      expect(inspection?.composite).toBe(block.children.length ? block.path : null)
      const shown = inspection!.groups.flatMap((group) =>
        ['Params', 'Controls', 'Inputs', 'Outputs', 'State'].includes(group.title)
          ? group.facts.map((row) => `${group.title} ${row.label}`)
          : [],
      )
      const group = { Param: 'Params', Control: 'Controls', In: 'Inputs', Out: 'Outputs', State: 'State' }
      const declared = block.declarations.map((declaration) => `${group[declaration.kind]} ${declaration.name}`)
      // Each declaration appears once, under its kind, in declaration order within it.
      expect([...shown].sort()).toEqual([...declared].sort())
      for (const title of Object.values(group)) {
        expect(shown.filter((row) => row.startsWith(title + ' '))).toEqual(
          declared.filter((row) => row.startsWith(title + ' ')),
        )
      }
      for (const row of inspection!.groups.flatMap((candidate) => candidate.facts)) {
        if (row.select) expect(inspect(structure, row.select)).not.toBeNull()
      }
      // Plain data, with no key left undefined for a copy to drop.
      expect(JSON.parse(JSON.stringify(inspection))).toStrictEqual(inspection)
    }
  })
})

describe('a port', () => {
  const ddc = read('ddc')

  test('an assembled output shows its resolved and declared shapes, its rate and every connection', () => {
    expect(inspect(ddc, { kind: 'port', path: 'root/dut', port: 'bands' })).toStrictEqual({
      selection: { kind: 'port', path: 'root/dut', port: 'bands' },
      title: 'bands',
      subtitle: 'Output of dut',
      composite: null,
      groups: [
        {
          title: 'Port',
          facts: [
            { label: 'Block', value: 'root/dut', select: { kind: 'block', path: 'root/dut' } },
            { label: 'Direction', value: 'Output' },
            { label: 'Dtype', value: '<c16' },
            { label: 'Shape', value: '(6, 256)' },
            { label: 'Declared shape', value: '(3 * C, N / 16)' },
            { label: 'Rate', value: '64,000 Hz' },
            { label: 'Storage', value: 'assembled_output' },
          ],
        },
        {
          title: 'Connections',
          facts: [
            { label: 'To', value: 'root/scope0.x', note: '[0:2]', select: { kind: 'wire', id: 'wire-2' } },
            { label: 'To', value: 'root/scope1.x', note: '[2:4]', select: { kind: 'wire', id: 'wire-4' } },
            { label: 'To', value: 'root/scope2.x', note: '[4:6]', select: { kind: 'wire', id: 'wire-6' } },
            { label: 'From', value: 'root/dut/ddc0.y', note: 'all → [0:2]', select: { kind: 'wire', id: 'wire-11' } },
            { label: 'From', value: 'root/dut/ddc1.y', note: 'all → [2:4]', select: { kind: 'wire', id: 'wire-12' } },
            { label: 'From', value: 'root/dut/ddc2.y', note: 'all → [4:6]', select: { kind: 'wire', id: 'wire-13' } },
          ],
        },
      ],
    })
  })

  test('a port outside the stream convention shows no rate', () => {
    const psd = inspect(ddc, { kind: 'port', path: 'root/scope1', port: 'psd' })
    expect(psd?.subtitle).toBe('Output of scope1')
    expect(facts(psd, 'Port').map((row) => row.label)).toEqual([
      'Block',
      'Direction',
      'Dtype',
      'Shape',
      'Declared shape',
      'Storage',
    ])
    const x = inspect(ddc, { kind: 'port', path: 'root/scope1', port: 'x' })
    expect(x?.subtitle).toBe('Input of scope1')
    expect(fact(x, 'Port', 'Direction')?.value).toBe('Input')
    expect(fact(x, 'Port', 'Rate')?.value).toBe('64,000 Hz')
  })

  test.each(FIXTURES)('%s: every port reports its declaration, rate, storage role and connections', (name) => {
    const structure = read(name)
    const { connections } = structure.description
    let ports = 0
    for (const block of structure.description.blocks) {
      for (const declaration of block.declarations) {
        if (declaration.kind !== 'In' && declaration.kind !== 'Out') continue
        ports++
        const inspection = inspect(structure, { kind: 'port', path: block.path, port: declaration.name })
        expect(inspection?.title).toBe(declaration.name)
        expect(fact(inspection, 'Port', 'Block')).toStrictEqual({
          label: 'Block',
          value: block.path,
          select: { kind: 'block', path: block.path },
        })
        expect(fact(inspection, 'Port', 'Direction')?.value).toBe(declaration.kind === 'In' ? 'Input' : 'Output')
        // After setup every port in these models has a resolved dtype and integer sizes.
        expect(declaration.dtype?.kind).toBe('resolved')
        expect(fact(inspection, 'Port', 'Dtype')?.value).toBe((declaration.dtype as { value: string }).value)
        const sizes = declaration.shape!.map((size) => (size as { value: number }).value)
        expect(sizes.every(Number.isInteger)).toBe(true)
        expect(fact(inspection, 'Port', 'Shape')?.value.replace(/[(),]/g, '').split(' ').filter(Boolean)).toEqual(
          sizes.map(String),
        )
        expect(fact(inspection, 'Port', 'Storage')?.value).toBe(block.storage![declaration.name])
        const rate = structure.rates.ports[block.path]?.[declaration.name]
        expect(fact(inspection, 'Port', 'Rate')?.value.replaceAll(',', '')).toBe(
          rate && `${rate.rate_exact!.numerator} Hz`,
        )
        const touching = connections.flatMap(({ source, destination }, index) =>
          [source, destination].some((end) => end.path === block.path && end.port === declaration.name)
            ? [`wire-${index}`]
            : [],
        )
        const listed = inspection!.groups.find((group) => group.title === 'Connections')?.facts ?? []
        expect(listed.map((row) => (row.select as { id: string }).id)).toEqual(touching)
        expect(JSON.parse(JSON.stringify(inspection))).toStrictEqual(inspection)
      }
    }
    expect(ports).toBeGreaterThan(0)
  })
})

describe('a wire', () => {
  const ddc = read('ddc')

  test('a wire into an assembled output shows its owner, both ends and the rows it fills', () => {
    const { connections } = ddc.description
    const index = connections.findIndex(
      ({ source, destination }) => source.path === 'root/dut/ddc1' && destination.path === 'root/dut',
    )
    expect(inspect(ddc, { kind: 'wire', id: `wire-${index}` })).toStrictEqual({
      selection: { kind: 'wire', id: `wire-${index}` },
      title: 'ddc1.y → dut.bands',
      subtitle: 'Connection',
      composite: null,
      groups: [
        {
          title: 'Connection',
          facts: [
            { label: 'Owner', value: 'root/dut', select: { kind: 'block', path: 'root/dut' } },
            { label: 'Source', value: 'root/dut/ddc1.y', select: { kind: 'port', path: 'root/dut/ddc1', port: 'y' } },
            { label: 'Source channels', value: 'all' },
            {
              label: 'Destination',
              value: 'root/dut.bands',
              select: { kind: 'port', path: 'root/dut', port: 'bands' },
            },
            { label: 'Destination channels', value: '[2:4]' },
          ],
        },
      ],
    })
  })

  test('a selection of source rows shows on the source end', () => {
    const index = ddc.description.connections.findIndex(
      ({ source, destination }) => source.path === 'root/dut' && destination.path === 'root/scope1',
    )
    const wire = inspect(ddc, { kind: 'wire', id: `wire-${index}` })
    expect(wire?.title).toBe('dut.bands → scope1.x')
    expect(fact(wire, 'Connection', 'Source channels')?.value).toBe('[2:4]')
    expect(fact(wire, 'Connection', 'Destination channels')?.value).toBe('all')
  })

  test.each(FIXTURES)('%s: every wire reports its connection record', (name) => {
    const structure = read(name)
    const range = (channels: { start: unknown; stop: unknown } | null) => {
      if (!channels) return 'all'
      const { start, stop } = channels as { start: { value: number }; stop: { value: number } }
      return `[${start.value}:${stop.value}]`
    }
    structure.description.connections.forEach(({ owner, source, destination }, index) => {
      const inspection = inspect(structure, { kind: 'wire', id: `wire-${index}` })
      expect(facts(inspection, 'Connection')).toStrictEqual([
        { label: 'Owner', value: owner, select: { kind: 'block', path: owner } },
        {
          label: 'Source',
          value: `${source.path}.${source.port}`,
          select: { kind: 'port', path: source.path, port: source.port },
        },
        { label: 'Source channels', value: range(source.channels) },
        {
          label: 'Destination',
          value: `${destination.path}.${destination.port}`,
          select: { kind: 'port', path: destination.path, port: destination.port },
        },
        { label: 'Destination channels', value: range(destination.channels) },
      ])
      expect(titles(inspection)).toEqual(['Connection'])
    })
  })
})

describe('what the document leaves open', () => {
  function withUnresolved(): StructureDocument {
    const structure = read('ddc')
    structure.description.unresolved = [
      { path: 'root', declaration: null, fact: 'topology', reason: 'The build did not finish.' },
      { path: 'root/dut', declaration: null, fact: 'channels', reason: 'Bounds await setup.' },
      { path: 'root/dut', declaration: 'freqs', fact: 'value_type', reason: 'The annotation is opaque.' },
      { path: 'root/dut', declaration: 'bands', fact: 'shape', reason: 'N is not known yet.' },
      { path: 'root/dut/ddc1', declaration: null, fact: 'storage', reason: 'Root setup has not succeeded.' },
    ]
    return structure
  }
  const unresolved = (structure: StructureDocument, selection: Selection) => {
    const inspection = inspect(structure, selection)
    return inspection?.groups.find((group) => group.title === 'Unresolved')?.facts ?? []
  }

  test('a block shows every unresolved fact recorded at its path, and no other block does', () => {
    const structure = withUnresolved()
    expect(unresolved(structure, { kind: 'block', path: 'root/dut' })).toStrictEqual([
      { label: 'channels', value: 'Bounds await setup.' },
      { label: 'value_type of freqs', value: 'The annotation is opaque.' },
      { label: 'shape of bands', value: 'N is not known yet.' },
    ])
    expect(unresolved(structure, { kind: 'block', path: 'root' })).toStrictEqual([
      { label: 'topology', value: 'The build did not finish.' },
    ])
    expect(unresolved(structure, { kind: 'block', path: 'root/dut/ddc1' })).toStrictEqual([
      { label: 'storage', value: 'Root setup has not succeeded.' },
    ])
    expect(unresolved(structure, { kind: 'block', path: 'root/dut/ddc1/tune' })).toEqual([])
    expect(titles(inspect(structure, { kind: 'block', path: 'root/dut' }))?.at(-1)).toBe('Unresolved')
  })

  test('a port shows the facts of its own declaration only', () => {
    const structure = withUnresolved()
    expect(unresolved(structure, { kind: 'port', path: 'root/dut', port: 'bands' })).toStrictEqual([
      { label: 'shape of bands', value: 'N is not known yet.' },
    ])
    expect(unresolved(structure, { kind: 'port', path: 'root/dut', port: 'x' })).toEqual([])
  })

  test('a wire shows unresolved channel bounds of the block that owns it', () => {
    const structure = withUnresolved()
    const owned = (owner: string) =>
      `wire-${structure.description.connections.findIndex((connection) => connection.owner === owner)}`
    expect(unresolved(structure, { kind: 'wire', id: owned('root/dut') })).toStrictEqual([
      { label: 'channels', value: 'Bounds await setup.' },
    ])
    expect(unresolved(structure, { kind: 'wire', id: owned('root') })).toEqual([])
    expect(unresolved(structure, { kind: 'wire', id: owned('root/dut/ddc1') })).toEqual([])
  })

  test('a block without a context or storage shows neither, and symbolic records stay symbolic', () => {
    const structure = read('ddc')
    const dut = structure.description.blocks.find((block) => block.path === 'root/dut')!
    dut.context = null
    dut.storage = null
    const bands = dut.declarations.find((declaration) => declaration.name === 'bands')!
    bands.dtype = { kind: 'symbol', name: 'Sample' }
    bands.shape = bands.declared_shape
    const block = inspect(structure, { kind: 'block', path: 'root/dut' })
    expect(titles(block)).toEqual(['Block', 'Params', 'Inputs', 'Outputs'])
    expect(facts(block, 'Outputs')).toStrictEqual([
      {
        label: 'bands',
        value: 'Sample (3 * C, N / 16)',
        select: { kind: 'port', path: 'root/dut', port: 'bands' },
      },
    ])
    const port = inspect(structure, { kind: 'port', path: 'root/dut', port: 'bands' })
    expect(facts(port, 'Port').map((row) => [row.label, row.value])).toEqual([
      ['Block', 'root/dut'],
      ['Direction', 'Output'],
      ['Dtype', 'Sample'],
      ['Shape', '(3 * C, N / 16)'],
      ['Declared shape', '(3 * C, N / 16)'],
      ['Rate', '64,000 Hz'],
    ])
  })

  test('names that every object inherits are looked up as the document has them', () => {
    const structure = read('ddc')
    const fir = structure.description.blocks.find((block) => block.path === 'root/dut/ddc1/fir')!
    const rename = (from: string, to: string) => {
      fir.declarations.find((declaration) => declaration.name === from)!.name = to
    }
    // `y` loses its rate and its storage role, `x` keeps both under a new name, and `factor` loses its value.
    rename('y', 'constructor')
    rename('x', 'valueOf')
    rename('factor', 'toString')
    const { x: rate } = structure.rates.ports[fir.path]!
    structure.rates.ports[fir.path] = { valueOf: rate! }
    fir.storage = { valueOf: 'connected_input' }
    const block = inspect(structure, { kind: 'block', path: fir.path })
    expect(fact(block, 'Params', 'toString')).toStrictEqual({ label: 'toString', value: 'not recorded', note: 'int' })
    expect(fact(block, 'Outputs', 'constructor')).toStrictEqual({
      label: 'constructor',
      value: '<c16 (2, 256)',
      select: { kind: 'port', path: fir.path, port: 'constructor' },
    })
    expect(fact(block, 'Inputs', 'valueOf')?.note).toBe('connected_input')
    const out = inspect(structure, { kind: 'port', path: fir.path, port: 'constructor' })
    expect(facts(out, 'Port').map((row) => row.label)).toEqual([
      'Block',
      'Direction',
      'Dtype',
      'Shape',
      'Declared shape',
    ])
    const into = inspect(structure, { kind: 'port', path: fir.path, port: 'valueOf' })
    expect(fact(into, 'Port', 'Rate')?.value).toBe('256,000 Hz')
    expect(fact(into, 'Port', 'Storage')?.value).toBe('connected_input')
  })

  test('a Param with no recorded value says so', () => {
    const structure = read('ddc')
    const fir = structure.description.blocks.find((block) => block.path === 'root/dut/ddc1/fir')!
    delete fir.parameters.factor
    expect(fact(inspect(structure, { kind: 'block', path: fir.path }), 'Params', 'factor')).toStrictEqual({
      label: 'factor',
      value: 'not recorded',
      note: 'int',
    })
  })

  test.each<[string, Selection]>([
    ['a block the document does not have', { kind: 'block', path: 'root/missing' }],
    ['a port its block does not declare', { kind: 'port', path: 'root/dut', port: 'y' }],
    ['a Param named as a port', { kind: 'port', path: 'root/dut', port: 'freqs' }],
    ['a wire past the last connection', { kind: 'wire', id: 'wire-999' }],
    ['a wire id that is not one', { kind: 'wire', id: 'root/dut' }],
  ])('%s has no facts', (_, selection) => {
    expect(inspect(read('ddc'), selection)).toBeNull()
  })
})

test('context counts and a fractional Param cannot silently lose precision', () => {
  const structure = read('ddc')
  const root = structure.description.blocks[0]!
  root.context!.n = 2 ** 53
  root.context!.channels = 2 ** 63
  root.parameters.noise = { kind: 'fraction', numerator: 2 ** 53, denominator: 2 }
  const item = inspect(structure, { kind: 'block', path: 'root' })
  expect(fact(item, 'Context', 'n')?.value).toBe('≈ 9.007199254740992e+15')
  expect(fact(item, 'Context', 'channels')?.value).toBe('≈ 9.223372036854776e+18')
  expect(fact(item, 'Params', 'noise')?.value).toBe('≈ 9.007199254740992e+15/2')
})
