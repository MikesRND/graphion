import { describe, expect, test } from 'vitest'
import { readStructure, type StructureDocument } from '../../src/core/structure'
import {
  EMPTY_WORKSPACE,
  reduce,
  sameItem,
  visibleAncestor,
  type Intent,
  type Selection,
  type Workspace,
} from '../../src/core/workspace'
import { FIXTURES, loadFixture, type FixtureName } from '../fixtures'

const read = (name: FixtureName) => readStructure(loadFixture(name))

/** What a view in another window would receive: the values and nothing else. */
const copy = <Message>(message: Message): Message => JSON.parse(JSON.stringify(message)) as Message

/** Deliver each intent as a copy and hand every answer on as a copy, as two windows would. */
function exchange(structure: StructureDocument, intents: Intent[], start: Workspace = EMPTY_WORKSPACE) {
  const delivered: Workspace[] = []
  let state = start
  for (const intent of intents) {
    state = copy(reduce(structure, copy(state), copy(intent)))
    delivered.push(state)
  }
  return delivered
}

function frozen<Value>(value: Value): Value {
  if (typeof value === 'object' && value !== null) {
    Object.values(value).forEach(frozen)
    Object.freeze(value)
  }
  return value
}

/** Every block, port and wire a document holds, by name. */
function items(structure: StructureDocument): Selection[] {
  const { blocks, connections } = structure.description
  return [
    ...blocks.map(({ path }): Selection => ({ kind: 'block', path })),
    ...blocks.flatMap(({ path, declarations }) =>
      declarations
        .filter(({ kind }) => kind === 'In' || kind === 'Out')
        .map(({ name }): Selection => ({ kind: 'port', path, port: name })),
    ),
    ...connections.map((_, index): Selection => ({ kind: 'wire', id: `wire-${index}` })),
  ]
}

describe('reduce', () => {
  test('expansion follows the model across scopes and remembers hidden descendants', () => {
    const dut = 'root/dut'
    const branch = dut + '/ddc1'
    const selection: Selection = { kind: 'block', path: branch + '/fir' }
    const states = exchange(read('ddc'), [
      { type: 'select', item: selection },
      { type: 'expand', path: dut },
      { type: 'expand', path: branch },
      { type: 'collapse', path: dut },
      { type: 'enter', path: dut },
      { type: 'up', path: 'root' },
      { type: 'expand', path: dut },
      { type: 'clear' },
    ])
    expect(states.map((state) => state.expanded)).toEqual([
      [], [dut], [dut, branch], [branch], [branch], [branch], [branch, dut], [branch, dut],
    ])
    expect(states.slice(0, -1).every((state) => sameItem(state.selection, selection))).toBe(true)
    expect(states.at(-1)).toEqual({ scope: 'root', expanded: [branch, dut], selection: null })
  })

  test('only a drawn composite can change its expansion, once per direction', () => {
    const model = frozen(read('ddc'))
    const path = 'root/dut'
    const closed = frozen<Workspace>({ ...EMPTY_WORKSPACE, expanded: [path + '/ddc1'] })
    const open = frozen(reduce(model, closed, { type: 'expand', path }))
    expect(reduce(model, open, { type: 'expand', path })).toBe(open)
    expect(reduce(model, closed, { type: 'collapse', path })).toBe(closed)
    expect(reduce(model, closed, { type: 'collapse', path: path + '/ddc1' })).toBe(closed)
    for (const path of ['root', 'root/stim', 'root/dut/ddc0', 'root/missing']) {
      expect(reduce(model, closed, { type: 'expand', path })).toBe(closed)
    }
  })

  test('enter and up preserve selection, while selecting and clearing preserve scope', () => {
    const item: Selection = { kind: 'port', path: 'root/dut', port: 'bands' }
    const branch = 'root/dut/ddc1'
    expect(exchange(read('ddc'), [
      { type: 'select', item },
      { type: 'enter', path: 'root/dut' },
      { type: 'enter', path: branch },
      { type: 'clear' },
      { type: 'select', item },
      { type: 'up', path: 'root' },
    ])).toStrictEqual([
      { expanded: [], scope: 'root', selection: item },
      { expanded: [], scope: 'root/dut', selection: item },
      { expanded: [], scope: branch, selection: item },
      { expanded: [], scope: branch, selection: null },
      { expanded: [], scope: branch, selection: item },
      { expanded: [], scope: 'root', selection: item },
    ])
  })

  test('only a reachable composite can open, and up must name an ancestor', () => {
    const structure = frozen(read('ddc'))
    const state = frozen<Workspace>({ expanded: [], scope: 'root/dut/ddc1', selection: null })
    for (const path of ['root/dut/ddc0', 'root/du', 'root/dut/ddc1', 'root/dut/ddc1/tune']) {
      expect(reduce(structure, state, { type: 'up', path })).toBe(state)
    }
    for (const path of ['root/missing', 'root/stim', 'root/dut/ddc1']) {
      expect(reduce(structure, state, { type: 'enter', path })).toBe(state)
    }
    expect(reduce(structure, state, { type: 'enter', path: 'root/dut/ddc0' }).scope).toBe('root/dut/ddc0')
  })

  test.each(FIXTURES)('%s: every block, port and wire can be selected by a copied message', (name) => {
    const structure = read(name)
    const all = items(structure)
    expect(all.length).toBeGreaterThan(structure.description.blocks.length)
    const states = exchange(
      structure,
      all.map((item) => ({ type: 'select', item })),
    )
    expect(states).toStrictEqual(all.map((selection) => ({ expanded: [], scope: 'root', selection })))
  })

  test('a conversation of copies selects, replaces and clears', () => {
    const tune: Selection = { kind: 'block', path: 'root/dut/ddc1/tune' }
    const bands: Selection = { kind: 'port', path: 'root/dut', port: 'bands' }
    const wire: Selection = { kind: 'wire', id: 'wire-12' }
    const states = exchange(read('ddc'), [
      { type: 'select', item: tune },
      { type: 'select', item: bands },
      { type: 'select', item: bands },
      { type: 'select', item: wire },
      { type: 'clear' },
      { type: 'clear' },
    ])
    expect(states).toStrictEqual([
      { expanded: [], scope: 'root', selection: tune },
      { expanded: [], scope: 'root', selection: bands },
      { expanded: [], scope: 'root', selection: bands },
      { expanded: [], scope: 'root', selection: wire },
      { expanded: [], scope: 'root', selection: null },
      { expanded: [], scope: 'root', selection: null },
    ])
  })

  test('the next state shares nothing with the intent and carries only the name', () => {
    const structure = read('ddc')
    const item = { kind: 'port', path: 'root/dut', port: 'bands', drawnAt: { x: 4 }, path2: 'root' }
    const intent = { type: 'select', item, sender: 'diagram' } as unknown as Intent
    const state = reduce(structure, EMPTY_WORKSPACE, intent)
    expect(state).toStrictEqual({ expanded: [], scope: 'root', selection: { kind: 'port', path: 'root/dut', port: 'bands' } })
    expect(state.selection).not.toBe(item)
    item.path = 'root/stim'
    item.port = 'y'
    expect(state.selection).toStrictEqual({ kind: 'port', path: 'root/dut', port: 'bands' })
  })

  test('the reducer changes neither the document nor the state it was given', () => {
    const structure = frozen(read('ddc'))
    const state = frozen<Workspace>({ expanded: [], scope: 'root', selection: { kind: 'block', path: 'root/dut' } })
    expect(reduce(structure, state, { type: 'select', item: { kind: 'wire', id: 'wire-0' } })).toStrictEqual({
      expanded: [], scope: 'root',
      selection: { kind: 'wire', id: 'wire-0' },
    })
    expect(reduce(structure, state, { type: 'clear' })).toStrictEqual({ expanded: [], scope: 'root', selection: null })
    expect(state).toStrictEqual({ expanded: [], scope: 'root', selection: { kind: 'block', path: 'root/dut' } })
  })

  test('an intent that changes nothing answers with the very state it was given', () => {
    const structure = read('ddc')
    const state: Workspace = { expanded: [], scope: 'root', selection: { kind: 'block', path: 'root/dut' } }
    expect(reduce(structure, state, copy({ type: 'select', item: { kind: 'block', path: 'root/dut' } }))).toBe(state)
    expect(reduce(structure, EMPTY_WORKSPACE, { type: 'clear' })).toBe(EMPTY_WORKSPACE)
  })

  const connections = read('ddc').description.connections.length
  test.each<[string, unknown]>([
    ['a block the document does not have', { type: 'select', item: { kind: 'block', path: 'root/missing' } }],
    ['a path that only starts like one', { type: 'select', item: { kind: 'block', path: 'root/du' } }],
    ['a port its block does not declare', { type: 'select', item: { kind: 'port', path: 'root/dut', port: 'y' } }],
    ['a Param named as a port', { type: 'select', item: { kind: 'port', path: 'root/dut', port: 'freqs' } }],
    ['a State named as a port', { type: 'select', item: { kind: 'port', path: 'root/dut/ddc1/tune', port: 'phase' } }],
    ['a port without its name', { type: 'select', item: { kind: 'port', path: 'root/dut' } }],
    ['a wire past the last connection', { type: 'select', item: { kind: 'wire', id: `wire-${connections}` } }],
    ['a wire id with a leading zero', { type: 'select', item: { kind: 'wire', id: 'wire-01' } }],
    ['a negative wire id', { type: 'select', item: { kind: 'wire', id: 'wire--1' } }],
    ['a fractional wire id', { type: 'select', item: { kind: 'wire', id: 'wire-1.5' } }],
    ['a wire id that is a number', { type: 'select', item: { kind: 'wire', id: 1 } }],
    ['a wire named by a block path', { type: 'select', item: { kind: 'wire', path: 'root/dut' } }],
    ['an item of an unknown kind', { type: 'select', item: { kind: 'scope', path: 'root/dut' } }],
    ['a path in place of an item', { type: 'select', item: 'root/dut' }],
    ['a list in place of an item', { type: 'select', item: [{ kind: 'block', path: 'root/dut' }] }],
    ['a select with no item', { type: 'select' }],
    ['an enter intent without a path', { type: 'enter', item: { kind: 'block', path: 'root/dut' } }],
    ['a non-string path', { type: 'enter', path: ['root/dut'] }],
    ['an intent of an unknown type', { type: 'jump', path: 'root/dut' }],
    ['no intent at all', null],
  ])('%s leaves the selection as it was', (_, intent) => {
    const structure = read('ddc')
    const state: Workspace = { expanded: [], scope: 'root', selection: { kind: 'block', path: 'root/stim' } }
    // Cast to Intent: a view in another window can send anything, whatever the type says.
    expect(reduce(structure, state, intent as Intent)).toBe(state)
    expect(reduce(structure, EMPTY_WORKSPACE, intent as Intent)).toBe(EMPTY_WORKSPACE)
  })

  test('the last connection of the document is still a wire', () => {
    const item: Selection = { kind: 'wire', id: `wire-${connections - 1}` }
    expect(reduce(read('ddc'), EMPTY_WORKSPACE, { type: 'select', item })).toStrictEqual({ expanded: [], scope: 'root', selection: item })
  })
})

describe('visibleAncestor', () => {
  const model = read('ddc')
  const dut = 'root/dut'
  const branch = 'root/dut/ddc1'
  const mark = (scope: string, selection: Selection | null) => visibleAncestor(model, { expanded: [], scope, selection })

  test('a block, port or wire inside a branch follows the visible ancestor', () => {
    const inside = items(model).filter((item) =>
      item.kind === 'wire'
        ? model.description.connections[Number(item.id.slice(5))]!.owner === branch
        : item.path.startsWith(branch + '/'),
    )
    expect(new Set(inside.map((item) => item.kind))).toEqual(new Set(['block', 'port', 'wire']))
    for (const item of inside) {
      expect(mark('root', item)).toBe(dut)
      const insideRoot = (expanded: string[]) => visibleAncestor(model, { scope: 'root', selection: item, expanded })
      expect(insideRoot([branch])).toBe(dut)
      expect(insideRoot([dut])).toBe(branch)
      expect(insideRoot([dut, branch])).toBeNull()
      expect(mark(dut, item)).toBe(branch)
      expect(mark(branch, item)).toBeNull()
      expect(mark('root/dut/ddc0', item)).toBeNull()
    }
  })

  test('a scope, its own ports and items drawn directly need no ancestor mark', () => {
    const port: Selection = { kind: 'port', path: dut, port: 'bands' }
    for (const scope of ['root', dut]) {
      expect(mark(scope, null)).toBeNull()
      expect(mark(scope, port)).toBeNull()
      expect(mark(scope, { kind: 'block', path: dut })).toBeNull()
    }
  })
})

describe('sameItem', () => {
  const block: Selection = { kind: 'block', path: 'root/dut' }
  const port: Selection = { kind: 'port', path: 'root/dut', port: 'x' }
  const wire: Selection = { kind: 'wire', id: 'wire-3' }

  test('copies of one name are the same item', () => {
    for (const item of [block, port, wire]) expect(sameItem(item, copy(item))).toBe(true)
    expect(sameItem(null, null)).toBe(true)
  })

  test('a block, its port, another port, a wire and nothing are all different', () => {
    const others: (Selection | null)[] = [
      block,
      port,
      { kind: 'port', path: 'root/dut', port: 'bands' },
      { kind: 'port', path: 'root/stim', port: 'x' },
      { kind: 'block', path: 'root/stim' },
      wire,
      { kind: 'wire', id: 'wire-4' },
      null,
    ]
    others.forEach((a, i) => others.forEach((b, j) => expect(sameItem(a, b)).toBe(i === j)))
  })
})
