import { defineConfig } from 'vitest/config'
import type { Rolldown } from 'vite'

// React Flow marks its bundle "use client" for server frameworks. The page has no
// server side, so the bundler's note that it drops the directive says nothing here.
const onLog: Rolldown.RolldownOptions['onLog'] = (level, log, handler) => {
  if (log.code !== 'MODULE_LEVEL_DIRECTIVE') handler(level, log)
}

// The page is served from a checkout by `python -m workbench`, so every URL is relative.
export default defineConfig(({ mode }) => ({
  base: './',
  build:
    mode === 'harness'
      ? {
          // The browser checks load the diagram into a frame from their own two pages.
          outDir: 'tests/browser/dist',
          emptyOutDir: true,
          rolldownOptions: { input: ['tests/browser/harness.html', 'tests/browser/frame.html'], onLog },
          chunkSizeWarningLimit: 2000,
        }
      : {
          outDir: 'dist',
          emptyOutDir: true,
          rolldownOptions: { onLog },
          // ELK ships as one file of about 1.5 MB. The page loads it from loopback.
          chunkSizeWarningLimit: 2000,
        },
  server: {
    // `npm run dev` reads the model from `python -m workbench NAME --port 8765 --no-browser`.
    proxy: { '/structure.json': 'http://127.0.0.1:8765' },
  },
  test: {
    include: ['tests/core/**/*.test.ts'],
    environment: 'node',
  },
}))
