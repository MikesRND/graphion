import { readdirSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { expect, test } from 'vitest'

const VIEWS = fileURLToPath(new URL('../../src/views/', import.meta.url))
// What a view must reach through its host. `host.window.requestAnimationFrame` passes,
// a bare `requestAnimationFrame` does not.
const PAGE_GLOBALS =
  /(?<![.\w$'"`-]|typeof )(window|document|globalThis|self|navigator|location|requestAnimationFrame|cancelAnimationFrame|ResizeObserver|getComputedStyle|devicePixelRatio|matchMedia)\b(?!\s*[:?]|['"`-])/

// The frame checks cannot see this mistake: inside the frame, the globals are the host.
test('views reach the page only through their host', () => {
  const offences = readdirSync(VIEWS)
    .filter((file) => /\.tsx?$/.test(file))
    .flatMap((file) =>
      readFileSync(VIEWS + file, 'utf8')
        .replace(/\/\*[\s\S]*?\*\//g, '')
        .split('\n')
        .map((line, index) => ({ file, line: index + 1, code: line.replace(/\/\/.*$/, '') }))
        .filter(({ code }) => PAGE_GLOBALS.test(code))
        .map(({ file, line, code }) => `${file}:${line} ${code.trim()}`),
    )
  expect(offences).toEqual([])
})
