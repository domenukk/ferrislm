import * as fs from 'fs';
import * as path from 'path';
import { defineConfig, devices } from '@playwright/test';

const wasmArtifactPath = path.resolve(__dirname, '../../app/web/pkg/flm_web_bg.wasm');
if (!fs.existsSync(wasmArtifactPath)) {
  throw new Error(
    `Missing ${wasmArtifactPath}. Run "python3 scripts/build_web_worker.py" before running Playwright E2E tests.`,
  );
}

const baseURL = process.env.FLM_WEB_URL ?? 'http://127.0.0.1:8085';

const videoMode: 'on' | 'off' | 'retain-on-failure' | 'on-first-retry' =
  process.env.PLAYWRIGHT_VIDEO === 'on'
    ? 'on'
    : process.env.PLAYWRIGHT_VIDEO === 'off'
      ? 'off'
      : 'retain-on-failure';

export default defineConfig({
  testDir: './specs',
  outputDir: process.env.PLAYWRIGHT_OUTPUT_DIR ?? './test-results',
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 2 : 0,
  workers: 1,
  reporter: [['list'], ['html', { open: 'never' }]],
  timeout: 150_000,
  expect: {
    timeout: 15_000,
  },
  use: {
    baseURL,
    trace: 'on-first-retry',
    screenshot: 'only-on-failure',
    video: videoMode,
    viewport: { width: 1280, height: 800 },
  },
  webServer: process.env.FLM_WEB_URL
    ? undefined
    : {
        command:
          'FLM_FORCE_TINY_FIXTURES=1 FLM_ALLOW_SYNTHETIC_HUB_FALLBACK=1 python3 ../../scripts/ranged_test_server.py 8085',
        url: 'http://127.0.0.1:8085/api/models/test-org/tiny-flm/tree/main',
        reuseExistingServer: !Boolean(process.env.CI),
        timeout: 30_000,
      },
  projects: [
    {
      name: 'chromium-webgpu',
      use: {
        ...devices['Desktop Chrome'],
        channel: 'chromium',
        launchOptions: {
          args: [
            '--no-proxy-server',
            '--enable-unsafe-webgpu',
            '--enable-features=Vulkan,UseSkiaRenderer',
            '--use-angle=vulkan',
            '--ignore-gpu-blocklist',
            `--unsafely-treat-insecure-origin-as-secure=${baseURL}`,
          ],
        },
      },
    },
  ],
});
