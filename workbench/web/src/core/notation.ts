// How the records of a structure document are written out for a reader. The diagram's
// range labels and the inspector's facts share these, so one fact reads the same in both.
import type { Bounds, Dimension, Dtype, ExactRate, Operand, Value, ValueType } from './structure'

const OPERATORS = { multiply: '*', divide: '/' } as const

/** One dimension or bound in the notation of the model's source: `4096`, `N`, `3 * C`. */
export function dimensionText(dimension: Dimension | Operand): string {
  switch (dimension.kind) {
    case 'resolved':
      return String(dimension.value)
    case 'symbol':
    case 'axis':
    case 'param':
      return dimension.name
    case 'fraction':
      return dimension.denominator === 1
        ? String(dimension.numerator)
        : `${dimension.numerator}/${dimension.denominator}`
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
  const sizes = shape.map((size) => (typeof size === 'number' ? String(size) : dimensionText(size)))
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
  return placed ? `${selected ?? 'all'} → ${placed}` : selected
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

// JSON keeps no difference between 10 and 10.0, so a whole float reads as an integer
// does and its type says which it is. An integer too large for a JSON number to hold
// has lost its last digits on the way here. It is marked as approximate, never shown
// with digits the model does not have.
function numberText(value: unknown): string | null {
  if (typeof value === 'number') {
    return Number.isInteger(value) && !Number.isSafeInteger(value) ? `≈ ${value.toExponential()}` : String(value)
  }
  // A float that JSON cannot carry arrives as a tag: nan, +inf or -inf. Python writes no plus sign.
  return isTagged(value) && typeof value.float === 'string' ? value.float.replace(/^\+/, '') : null
}

function literalText(value: unknown): string {
  if (value === null) return 'None'
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (typeof value === 'string') return JSON.stringify(value)
  const number = numberText(value)
  if (number !== null) return number
  if (isTagged(value)) {
    const real = numberText(value.real)
    const imaginary = numberText(value.imag)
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
      return `${String(value.numerator)}/${String(value.denominator)}`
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

const grouped = (integer: number) => integer.toLocaleString('en-US')

/** A rate in hertz. Only an integer or Fraction rate is exact, and only those are shown as one. */
export function rateText(rate: number, exact: ExactRate | null): string {
  if (!exact) return `${rate} Hz (float)`
  const { numerator, denominator } = exact
  // An exact rate whose integers did not survive JSON is no longer exact here.
  if (!Number.isSafeInteger(numerator) || !Number.isSafeInteger(denominator)) return `≈ ${rate} Hz`
  return denominator === 1 ? `${grouped(numerator)} Hz` : `${grouped(numerator)}/${grouped(denominator)} Hz`
}
