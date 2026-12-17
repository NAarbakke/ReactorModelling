// Drive the running site (reactorcore serve) through every view and save screenshots.
//   PLAYWRIGHT_BROWSERS_PATH=web/.playwright node web/scripts/smoke.mjs [url]
// Screenshots go to web/screenshots/; console errors are printed and fail the run.
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const url = process.argv[2] ?? "http://127.0.0.1:8765/";
const out = fileURLToPath(new URL("../screenshots/", import.meta.url));
mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1480, height: 1000 } });
const errors = [];
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
page.on("pageerror", (e) => errors.push(String(e)));

const shot = async (name) => {
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${out}${name}.png`, fullPage: true });
  console.log(`screenshot ${name}`);
};
// Views dim (.stale) while what they show is out of date.
const fresh = (timeout) =>
  page.waitForFunction(() => !document.querySelector(".content .stale"), null, { timeout });
const tab = (label) => page.getByRole("tab", { name: label }).click();

await page.goto(url);
await page.evaluate(() => localStorage.clear());
await page.reload();
await page.getByRole("button", { name: "Run", exact: true }).click();
await page.getByText(/Feasible|Infeasible/).first().waitFor({ timeout: 60_000 });
await shot("1-overview");

await tab("Axial profiles");
await page.getByText("Peak fuel temperature").first().waitFor();
await shot("2-profiles");

await tab("Neutron flux");
await page.getByText("Group 1").waitFor();
await shot("3-flux");

await tab("Reactivity");
await page.getByText("Drum worth curve").waitFor({ timeout: 90_000 });
await page.getByText("Mission burnup").waitFor();
await shot("4-drums");

await tab("Details & warnings");
await shot("5-details");

await tab("Water ingress");
await page.getByText("Can the flooded core be held subcritical?").waitFor({ timeout: 60_000 });
await shot("6-water-ingress");
await page.getByRole("button", { name: "Add control rods" }).click();
await page.getByText("Inserting the rods").waitFor({ timeout: 90_000 });
const solved = page.waitForResponse((r) => r.url().endsWith("/api/flood"), { timeout: 90_000 });
await page.locator("summary", { hasText: "Central shaft" }).getByRole("checkbox").check();
await solved;
await fresh(90_000);
await shot("7-water-rods-shaft");
await page.getByRole("button", { name: "Run", exact: true }).click();
await tab("Overview");
await fresh(60_000);
await shot("8-overview-shaft");

await tab("Design-space map");
await page.getByLabel("x axis points").fill("3");
await page.getByLabel("y axis points").fill("3");
await page.getByRole("button", { name: "Run sweep" }).click();
await page.getByText(/solved, rest cached/).waitFor({ timeout: 240_000 });
await shot("9-design-map");

await page.getByRole("button", { name: "dark" }).click();
await tab("Overview");
await shot("10-overview-dark");
await tab("Axial profiles");
await shot("11-profiles-dark");

await browser.close();
if (errors.length) {
  console.error("console errors:\n" + errors.join("\n"));
  process.exit(1);
}
console.log("no console errors");
