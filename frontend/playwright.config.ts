import { defineConfig } from "@playwright/test";

const API_PORT = 8100;
const WEB_PORT = 4180;

export default defineConfig({
  testDir: "e2e",
  // One story, told in order, on one database.
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  use: {
    baseURL: `http://127.0.0.1:${WEB_PORT}`,
    viewport: { width: 1280, height: 900 },
    trace: "retain-on-failure",
    permissions: ["clipboard-read", "clipboard-write"],
    // For machines that already have a browser.
    launchOptions: { executablePath: process.env.CHROME_PATH },
  },
  webServer: [
    {
      command: `uv run python tests/serve.py ${API_PORT} ../frontend/test-results/papers`,
      cwd: "../backend",
      url: `http://127.0.0.1:${API_PORT}/health/ready`,
      gracefulShutdown: { signal: "SIGINT", timeout: 15_000 },
      timeout: 60_000,
    },
    {
      command: `npm run build && npx vite preview --host 127.0.0.1 --port ${WEB_PORT} --strictPort --bypass-lock`,
      env: { API_URL: `http://127.0.0.1:${API_PORT}` },
      url: `http://127.0.0.1:${WEB_PORT}`,
      timeout: 60_000,
    },
  ],
});
