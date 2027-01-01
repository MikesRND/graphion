// How the records of a structure document are written out for a reader. The diagram's
// range labels and the inspector's facts share these, so one fact reads the same in both.
import type { Bounds, Dimension, Dtype, ExactRate, Operand, Value, ValueType } from './structure'

const OPERATORS = { multiply: '*', divide: '/' } as const

/** One dimension or bound in the notation of the model's source: `4096`, `N`, `3 * C`. */
export function dimensionText(dimension: Dimension | Operand): string {
  switch (dimension.kind) {
    case 'resolved':
      return integerText(dimension.value)
    case 'symbol':
    case 'axis':
    case 'param':
      return dimension.name
    case 'fraction':
      return dimension.denominator === 1
        ? integerText(dimension.numerator)
        : fractionText(dimension.numerator, dimension.denominator)
    case 'expression': {
      // Only a nested operation needs brackets to keep its grouping.
      const side = (operand: Operand) =>
        operand.kind === 'expression' || (operand.kind === 'fraction' && operand.denominator !== 1)
          ? `(${dimensionText(operand)})`
          : dimensionText(operand)
      return `${side(dimension.left)} ${OPERATORS[dimension.operator] ?? '?'} ${side(dimension.right)}`
    }
    // A size that could not be read has no notation. The document's unresolved facts say why.
    default:
      return '?'
  }
}

/** A shape as the tuple NumPy would print: `(2, 4096)`, `(101,)` and `()` for no axes. */
export function shapeText(shape: readonly (Dimension | number)[]): string {
  const sizes = shape.map((size) => (typeof size === 'number' ? integerText(size) : dimensionText(size)))
  return sizes.length === 1 ? `(${sizes[0]},)` : `(${sizes.join(', ')})`
}

/** The half-open rows of one end of a connection, or null when it carries the whole port. */
export function rangeText(channels: Bounds): string | null {
  return channels && `[${dimensionText(channels.start)}:${dimensionText(channels.stop)}]`
}

/**
 * The rows a connection selects and fills, or null between whole ports. A bare range
 * selects source rows. Placement on a destination always follows an arrow.
 */
export function rowsText(source: Bounds, destination: Bounds): string | null {
  const selected = rangeText(source)
  const placed = rangeText(destination)
  if (!placed) return selected
  return selected ? `${selected} → ${placed}` : `→ ${placed}`
}

export function dtypeText(dtype: Dtype): string {
  if (dtype.kind === 'resolved') return dtype.value
  return dtype.kind === 'symbol' ? dtype.name : `invalid ${dtype.type}`
}

export function typeText(type: ValueType): string {
  if (type.kind === 'array') return 'Array'
  if (type.kind === 'opaque') return `opaque ${type.type}`
  return type.module === 'builtins' ? type.qualname : `${type.module}.${type.qualname}`
}

const isTagged = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null

// Parsing JSON can round an integer or turn it into infinity. Real infinities
// in the model are tagged strings, so they remain distinct from overflow.
const unsafeWhole = (value: number) => Number.isInteger(value) && !Number.isSafeInteger(value)

function digits(value: number): string {
  if (!Number.isFinite(value)) return value < 0 ? '-overflow' : 'overflow'
  if (Object.is(value, -0)) return '-0'
  return unsafeWhole(value) ? value.toExponential() : String(value)
}

/** An integer, or a literal whose whole float and integer spellings parsed alike. */
export function integerText(value: number): string {
  return unsafeWhole(value) ? `≈ ${digits(value)}` : digits(value)
}

function fractionText(numerator: number, denominator: number): string {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator)) {
    // An overflow has no numeric approximation. The other part may still be rounded.
    const part = (value: number) => (unsafeWhole(value) ? `(${integerText(value)})` : digits(value))
    return `${part(numerator)}/${part(denominator)}`
  }
  const text = `${digits(numerator)}/${digits(denominator)}`
  return Number.isSafeInteger(numerator) && Number.isSafeInteger(denominator) ? text : `≈ ${text}`
}

// Both components are floats by schema, even if their values happen to be whole.
function floatText(value: unknown): string | null {
  if (typeof value === 'number') return digits(value)
  return isTagged(value) && typeof value.float === 'string' ? value.float.replace(/^\+/, '') : null
}

function literalText(value: unknown): string {
  if (value === null) return 'None'
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (typeof value === 'string') return JSON.stringify(value)
  if (typeof value === 'number') return integerText(value)
  const number = floatText(value)
  if (number !== null) return number
  if (isTagged(value)) {
    const real = floatText(value.real)
    const imaginary = floatText(value.imag)
    // Only a negative imaginary part brings its own sign.
    if (real !== null && imaginary !== null) return `(${real}${imaginary.startsWith('-') ? '' : '+'}${imaginary}j)`
  }
  return '?'
}

/**
 * A represented Param value or declared default. None, booleans, strings and complex
 * numbers are spelled as Python spells them. A value the description does not carry
 * is named by its type and never invented.
 */
export function valueText(value: Value): string {
  switch (value.kind) {
    case 'literal': {
      const text = literalText(value.value)
      // A NumPy scalar keeps its dtype beside the value.
      return typeof value.dtype === 'string' ? `${text} (${value.dtype})` : text
    }
    case 'fraction':
      return typeof value.numerator === 'number' && typeof value.denominator === 'number'
        ? fractionText(value.numerator, value.denominator)
        : '?'
    case 'summary': {
      const { shape } = value
      const sizes = Array.isArray(shape) && shape.every((size): size is number => typeof size === 'number')
      return `${String(value.dtype)} array ${sizes ? shapeText(shape) : '?'}`
    }
    case 'opaque':
      return `opaque ${String(value.type)}`
    case 'required':
      return 'required'
    default:
      return `unrecognised ${value.kind}`
  }
}

// Group only safe integer parts. When either is unsafe the export's floating
// rate is a better approximation than dividing the two rounded integers.
const grouped = (integer: number) => integer.toLocaleString('en-US')

/** A rate in hertz. Only an integer or Fraction rate is exact, and only those are shown as one. */
export function rateText(rate: number, exact: ExactRate | null): string {
  if (!Number.isFinite(rate)) return `${digits(rate)} Hz`
  if (!exact) return `${rate} Hz (float)`
  const { numerator, denominator } = exact
  if (!Number.isSafeInteger(numerator) || !Number.isSafeInteger(denominator)) return `≈ ${rate} Hz`
  return denominator === 1 ? `${grouped(numerator)} Hz` : `${grouped(numerator)}/${grouped(denominator)} Hz`
}
