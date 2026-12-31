import { describe, expect, test } from 'vitest'
import { readStructure, type StructureDocument } from '../../src/core/structure'
import {
  EMPTY_WORKSPACE,
  reduce,
  sameItem,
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
  test.each(FIXTURES)('%s: every block, port and wire can be selected by a copied message', (name) => {
    const structure = read(name)
    const all = items(structure)
    expect(all.length).toBeGreaterThan(structure.description.blocks.length)
    const states = exchange(
      structure,
      all.map((item) => ({ type: 'select', item })),
    )
    expect(states).toStrictEqual(all.map((selection) => ({ selection })))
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
      { selection: tune },
      { selection: bands },
      { selection: bands },
      { selection: wire },
      { selection: null },
      { selection: null },
    ])
  })

  test('the next state shares nothing with the intent and carries only the name', () => {
    const structure = read('ddc')
    const item = { kind: 'port', path: 'root/dut', port: 'bands', drawnAt: { x: 4 }, path2: 'root' }
    const intent = { type: 'select', item, sender: 'diagram' } as unknown as Intent
    const state = reduce(structure, EMPTY_WORKSPACE, intent)
    expect(state).toStrictEqual({ selection: { kind: 'port', path: 'root/dut', port: 'bands' } })
    expect(state.selection).not.toBe(item)
    item.path = 'root/stim'
    item.port = 'y'
    expect(state.selection).toStrictEqual({ kind: 'port', path: 'root/dut', port: 'bands' })
  })

  test('the reducer changes neither the document nor the state it was given', () => {
    const structure = frozen(read('ddc'))
    const state = frozen<Workspace>({ selection: { kind: 'block', path: 'root/dut' } })
    expect(reduce(structure, state, { type: 'select', item: { kind: 'wire', id: 'wire-0' } })).toStrictEqual({
      selection: { kind: 'wire', id: 'wire-0' },
    })
    expect(reduce(structure, state, { type: 'clear' })).toStrictEqual({ selection: null })
    expect(state).toStrictEqual({ selection: { kind: 'block', path: 'root/dut' } })
  })

  test('an intent that changes nothing answers with the very state it was given', () => {
    const structure = read('ddc')
    const state: Workspace = { selection: { kind: 'block', path: 'root/dut' } }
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
    ['an intent of an unknown type', { type: 'enter', item: { kind: 'block', path: 'root/dut' } }],
    ['no intent at all', null],
  ])('%s leaves the selection as it was', (_, intent) => {
    const structure = read('ddc')
    const state: Workspace = { selection: { kind: 'block', path: 'root/stim' } }
    // Cast to Intent: a view in another window can send anything, whatever the type says.
    expect(reduce(structure, state, intent as Intent)).toBe(state)
    expect(reduce(structure, EMPTY_WORKSPACE, intent as Intent)).toBe(EMPTY_WORKSPACE)
  })

  test('the last connection of the document is still a wire', () => {
    const item: Selection = { kind: 'wire', id: `wire-${connections - 1}` }
    expect(reduce(read('ddc'), EMPTY_WORKSPACE, { type: 'select', item })).toStrictEqual({ selection: item })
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
