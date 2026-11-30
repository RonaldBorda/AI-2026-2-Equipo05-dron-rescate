const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { chromium } = require("playwright");

async function waitForServer(url, timeoutMs = 10000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error(`Servidor no disponible en ${url}`);
}

(async () => {
  const server = spawn("python3", ["-m", "http.server", "4173"], {
    cwd: process.cwd(),
    stdio: "ignore",
  });
  let browser;
  try {
    await waitForServer("http://127.0.0.1:4173/");
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const consoleErrors = [];
    page.on("console", (message) => {
      if (message.type() === "error") consoleErrors.push(message.text());
    });
    page.on("pageerror", (error) => consoleErrors.push(error.message));

    await page.goto("http://127.0.0.1:4173/", {
      waitUntil: "networkidle",
      timeout: 60000,
    });
    await page.waitForFunction(() => {
      const state = window.__AERO_RESCUE__?.getState();
      return state && (state.mlpStatus === "ready" || state.mlpStatus === "error");
    }, null, { timeout: 60000 });

    const before = await page.evaluate(() => window.__AERO_RESCUE__.getState());
    assert.equal(before.mlpReady, true, "El MLP debe terminar el entrenamiento");
    assert.equal(before.mlpError, null);

    await page.selectOption("#algorithm-select", "mlp");
    await page.click("#start-button");
    await page.waitForFunction(() => {
      const state = window.__AERO_RESCUE__?.getState();
      return state?.lastMoved && state.drone.battery < 100;
    }, null, { timeout: 10000 });

    const after = await page.evaluate(() => window.__AERO_RESCUE__.getState());
    assert.equal(after.algorithm, "mlp");
    assert.equal(after.lastMoved, true);
    assert.equal(after.lastAction >= 0 && after.lastAction <= 3, true);
    assert.notEqual(after.drone.x + after.drone.z,
      before.drone.x + before.drone.z);
    assert.equal(consoleErrors.length, 0, consoleErrors.join("\n"));
    console.log(JSON.stringify({ before, after, consoleErrors }, null, 2));
  } finally {
    if (browser) await browser.close();
    server.kill("SIGTERM");
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
