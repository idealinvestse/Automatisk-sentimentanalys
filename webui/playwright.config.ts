import { defineConfig, devices } from "@playwright/test";

/**
 * Playwright config for the Next.js webui smoke tests.
 * Starts the dev server on port 3000 and runs a smoke test per route.
 */
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: process.env.CI ? 1 : undefined,
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: "http://localhost:3000",
    trace: "on-first-retry",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    // Clear stale production build output from `npm run build` before starting
    // Next 16 Turbopack `next dev` (otherwise dynamic routes like /calls/[id] can panic).
    // Only runs when Playwright starts a fresh server (respects reuseExistingServer).
    command:
      "node -e \"require('fs').rmSync('.next', { recursive: true, force: true })\" && npm run dev",
    url: "http://localhost:3000",
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
