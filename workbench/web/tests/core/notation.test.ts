import { describe, expect, test } from 'vitest'
import {
  dimensionText,
  dtypeText,
  rangeText,
  rateText,
  rowsText,
  shapeText,
  typeText,
  valueText,
} from '../../src/core/notation'
import type { Bounds, Dimension, Operand } from '../../src/core/structure'

const size = (value: number): Dimension => ({ kind: 'resolved', value })
const constant = (numerator: number, denominator = 1): Operand => ({ kind: 'fraction', numerator, denominator })
const C: Operand = { kind: 'symbol', name: 'C' }
const N: Operand = { kind: 'symbol', name: 'N' }
const rows = (start: number, stop: number): Bounds => ({ start: size(start), stop: size(stop) })

describe('dimensions and shapes', () => {
  test.each<[Dimension | Operand, string]>([
    [size(4096), '4096'],
    [C, 'C'],
    [{ kind: 'axis', name: 'nfft' }, 'nfft'],
    [{ kind: 'param', name: 'factor' }, 'factor'],
    [constant(16), '16'],
    [constant(3, 4), '3/4'],
    [{ kind: 'expression', operator: 'multiply', left: constant(3), right: C }, '3 * C'],
    [{ kind: 'expression', operator: 'divide', left: N, right: constant(16) }, 'N / 16'],
    [{ kind: 'expression', operator: 'multiply', left: constant(3, 4), right: N }, '(3/4) * N'],
    [
      {
        kind: 'expression',
        operator: 'divide',
        left: { kind: 'expression', operator: 'multiply', left: N, right: { kind: 'param', name: 'up' } },
        right: { kind: 'param', name: 'down' },
      },
      '(N * up) / down',
    ],
    [{ kind: 'invalid', type: 'builtins.str' }, '?'],
  ])('%j reads %s', (dimension, text) => {
    expect(dimensionText(dimension)).toBe(text)
  })

  test('unsafe numbers are marked in dimensions, shapes and bounds', () => {
    const large = 2 ** 53
    const rounded = '≈ 9.007199254740992e+15'
    expect(dimensionText(constant(large, 3))).toBe(`${rounded}/3`)
    expect(dimensionText(constant(large))).toBe(rounded)
    expect(shapeText([large, size(large)])).toBe(`(${rounded}, ${rounded})`)
    expect(rangeText(rows(2, large))).toBe(`[2:${rounded}]`)
  })

  test('a shape is the tuple NumPy prints', () => {
    expect(shapeText([size(2), size(4096)])).toBe('(2, 4096)')
    expect(shapeText([size(101)])).toBe('(101,)')
    expect(shapeText([])).toBe('()')
    expect(shapeText([101])).toBe('(101,)')
    expect(shapeText([C, { kind: 'expression', operator: 'divide', left: N, right: constant(16) }])).toBe('(C, N / 16)')
  })

  test('a range is half open, and placement on a destination follows an arrow', () => {
    expect(rangeText(null)).toBeNull()
    expect(rangeText(rows(2, 4))).toBe('[2:4]')
    expect(rowsText(null, null)).toBeNull()
    expect(rowsText(rows(2, 4), null)).toBe('[2:4]')
    expect(rowsText(null, rows(2, 4))).toBe('all → [2:4]')
    expect(rowsText(rows(0, 2), rows(2, 4))).toBe('[0:2] → [2:4]')
    expect(
      rangeText({ start: C, stop: { kind: 'expression', operator: 'multiply', left: constant(2), right: C } }),
    ).toBe('[C:2 * C]')
  })
})

describe('types, dtypes and rates', () => {
  test('a dtype is its NumPy string, its symbol or the type that was refused', () => {
    expect(dtypeText({ kind: 'resolved', value: '<c16' })).toBe('<c16')
    expect(dtypeText({ kind: 'symbol', name: 'Sample' })).toBe('Sample')
    expect(dtypeText({ kind: 'invalid', type: 'builtins.object' })).toBe('invalid builtins.object')
  })

  test('a built-in type goes by its bare name and any other by module and name', () => {
    expect(typeText({ kind: 'array' })).toBe('Array')
    expect(typeText({ kind: 'named', module: 'builtins', qualname: 'float' })).toBe('float')
    expect(typeText({ kind: 'named', module: 'numpy', qualname: 'ndarray' })).toBe('numpy.ndarray')
    expect(typeText({ kind: 'opaque', type: 'typing.Union' })).toBe('opaque typing.Union')
  })

  test('only an integer or Fraction rate is written as exact', () => {
    expect(rateText(1024000, { numerator: 1024000, denominator: 1 })).toBe('1,024,000 Hz')
    expect(rateText(64000 / 3, { numerator: 64000, denominator: 3 })).toBe('64,000/3 Hz')
    expect(rateText(44100, null)).toBe('44100 Hz (float)')
    expect(rateText(Infinity, { numerator: Infinity, denominator: 1 })).toBe('overflow Hz')
    expect(rateText(0.5, null)).toBe('0.5 Hz (float)')
    // An exact rate whose integers JSON could not hold is shown as the approximation it now is.
    expect(rateText(2 ** 60, { numerator: 2 ** 60, denominator: 1 })).toBe('≈ 1152921504606847000 Hz')
    expect(rateText(0.5, { numerator: 2 ** 59, denominator: 2 ** 60 })).toBe('≈ 0.5 Hz')
  })
})

describe('values', () => {
  // Start with Python-sized integers in JSON. Stringifying an already overflowed number would give null.
  const huge = '1' + '0'.repeat(400)
  const rounded = '9007199254740993'
  test.each([
    [huge, '3', 'overflow/3'],
    ['-' + huge, '3', '-overflow/3'],
    ['1', huge, '1/overflow'],
    [huge, rounded, 'overflow/(≈ 9.007199254740992e+15)'],
    [rounded, huge, '(≈ 9.007199254740992e+15)/overflow'],
  ])('fraction overflow reads $2', (top, bottom, expected) => {
    const value = JSON.parse(`{"kind":"fraction","numerator":${top},"denominator":${bottom}}`)
    expect(valueText(value)).toBe(expected)
  })

  test.each<[Record<string, unknown> & { kind: string }, string]>([
    [{ kind: 'literal', value: null }, 'None'],
    [{ kind: 'literal', value: true }, 'True'],
    [{ kind: 'literal', value: false }, 'False'],
    [{ kind: 'literal', value: 0 }, '0'],
    [{ kind: 'literal', value: 0.01 }, '0.01'],
    [{ kind: 'literal', value: -3 }, '-3'],
    [{ kind: 'literal', value: 'hann' }, '"hann"'],
    [{ kind: 'literal', value: '' }, '""'],
    [{ kind: 'literal', value: { float: 'nan' } }, 'nan'],
    [{ kind: 'literal', value: { float: '-inf' } }, '-inf'],
    [{ kind: 'literal', value: { float: '+inf' } }, 'inf'],
    [{ kind: 'literal', value: { real: { float: '+inf' }, imag: 2 } }, '(inf+2j)'],
    [{ kind: 'literal', value: { real: 0, imag: { float: '-inf' } } }, '(0-infj)'],
    [{ kind: 'literal', value: { real: 0, imag: { float: 'nan' } } }, '(0+nanj)'],
    // JSON has one number type: a whole float arrives as the integer does.
    [{ kind: 'literal', value: 10.0 }, '10'],
    [{ kind: 'literal', value: 2 ** 53 - 1 }, '9007199254740991'],
    // An untagged number may be a rounded integer even if it was written as a float.
    [{ kind: 'literal', value: 1e20 }, '≈ 1e+20'],
    [{ kind: 'literal', value: JSON.parse('1' + '0'.repeat(400)) }, 'overflow'],
    [{ kind: 'literal', value: -Infinity }, '-overflow'],
    [{ kind: 'literal', value: { real: 1, imag: -2e16 } }, '(1-2e+16j)'],
    [{ kind: 'literal', value: { real: 2e16, imag: -0 } }, '(2e+16-0j)'],
    [{ kind: 'fraction', numerator: 2 ** 53, denominator: 2 }, '≈ 9.007199254740992e+15/2'],
    [{ kind: 'fraction', numerator: 2, denominator: 2 ** 53 }, '≈ 2/9.007199254740992e+15'],
    [{ kind: 'literal', value: 2 ** 63 }, '≈ 9.223372036854776e+18'],
    [{ kind: 'literal', value: -(2 ** 53) }, '≈ -9.007199254740992e+15'],
    [{ kind: 'summary', dtype: '<f8', shape: [2, '4'] }, '<f8 array ?'],
    [{ kind: 'summary', dtype: '<f8', shape: 101 }, '<f8 array ?'],
    [{ kind: 'literal', value: { real: 1, imag: 2 } }, '(1+2j)'],
    [{ kind: 'literal', value: { real: 0.5, imag: -0.25 } }, '(0.5-0.25j)'],
    [{ kind: 'literal', value: { real: { float: 'nan' }, imag: { float: '+inf' } } }, '(nan+infj)'],
    [{ kind: 'literal', value: 3, dtype: '<i8' }, '3 (<i8)'],
    [{ kind: 'literal', value: { real: 1, imag: 0 }, dtype: '<c16' }, '(1+0j) (<c16)'],
    [{ kind: 'fraction', numerator: 3, denominator: 4 }, '3/4'],
    [{ kind: 'summary', dtype: '<f8', shape: [101] }, '<f8 array (101,)'],
    [{ kind: 'summary', dtype: '<c16', shape: [2, 4] }, '<c16 array (2, 4)'],
    [{ kind: 'summary', dtype: '<f8', shape: [] }, '<f8 array ()'],
    [{ kind: 'opaque', type: 'builtins.tuple' }, 'opaque builtins.tuple'],
    [{ kind: 'required' }, 'required'],
    [{ kind: 'literal', value: { colour: 'red' } }, '?'],
    [{ kind: 'quantity', value: 3, unit: 'Hz' }, 'unrecognised quantity'],
  ])('%j reads %s', (value, text) => {
    expect(valueText(value)).toBe(text)
  })
})
