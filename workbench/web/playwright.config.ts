import { defineConfig } from '@playwright/test'

// Both servers take a free port and announce it. Playwright reads each port from the
// output and passes it to the checks in the environment.
export default defineConfig({
  testDir: 'tests/browser',
  outputDir: 'tests/browser/results',
  forbidOnly: !!process.env.CI,
  fullyParallel: true,
  reporter: 'list',
  use: {
    // The installed Chrome, as the spikes used. No browser download is needed.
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
    {
      // The real launcher with the built page, for the checks of what a user opens.
      name: 'Workbench',
      command: 'uv run --locked python -m workbench time-domain --no-browser',
      cwd: '../..',
      wait: { stdout: /Workbench is at http:\/\/127\.0\.0\.1:(?<workbench_port>\d+)\// },
      reuseExistingServer: false,
    },
  ],
})
