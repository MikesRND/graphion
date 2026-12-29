import type { TextMeasure } from '../layout/metrics'
import type { ViewHost } from './host'

/** Measure text with the fonts of the host's own document, where it will be drawn. */
export function textMeasure(host: ViewHost): TextMeasure {
  const context = host.container.ownerDocument.createElement('canvas').getContext('2d')
  if (!context) throw new Error('This browser gives the Workbench no 2D canvas to measure text with.')
  return (text, font) => {
    context.font = font
    return context.measureText(text).width
  }
}
