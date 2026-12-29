import { defineConfig } from '@playwright/test'
import { portName, TOPOLOGIES } from './tests/browser/launchers'

// Each server takes a free port and announces it on stdout.
export default defineConfig({
  testDir: 'tests/browser',
  outputDir: 'tests/browser/results',
  forbidOnly: !!process.env.CI,
  fullyParallel: true,
  reporter: 'list',
  use: {
    // Use the installed Chrome without downloading a browser.
    channel: 'chrome',
    viewport: { width: 1280, height: 800 },
  },
  webServer: [
    {
      name: 'Harness',
      command: 'npx vite preview --outDir tests/browser/dist --host 127.0.0.1 --port 0',
      // Plain output, so the address can be read from it.
      env: { FORCE_COLOR: '0' },
      wait: { stdout: /http:\/\/127\.0\.0\.1:(?<harness_port>\d+)\// },
      reuseExistingServer: false,
    },
    ...TOPOLOGIES.map((name) => ({
      name: `Workbench ${name}`,
      command: `uv run --locked python -m workbench ${name} --no-browser`,
      cwd: '../..',
      wait: { stdout: new RegExp(String.raw`Workbench is at http://127\.0\.0\.1:(?<${portName(name)}>\d+)/`) },
      reuseExistingServer: false,
    })),
  ],
})
