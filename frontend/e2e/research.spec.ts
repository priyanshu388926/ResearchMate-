import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

const password = "correct horse battery";

async function register(page: Page, name: string) {
  await page.goto("/");
  await page.getByRole("button", { name: "Create an account" }).click();
  await page.getByLabel("Name").fill(name);
  await page.getByLabel("Email").fill(`${name}-${Date.now()}@example.com`);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Create account" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toContainText(name);
}

const visit = (page: Page, place: string) =>
  page.getByRole("navigation", { name: "Workspace" }).getByRole("link", { name: place }).click();

async function expectAccessible(page: Page) {
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map(({ id, nodes }) => [id, nodes.map((node) => node.target)])).toEqual([]);
}

async function uploadPapers(page: Page, ...names: string[]) {
  await visit(page, "My Papers");
  await page.getByTestId("upload").setInputFiles(names.map((name) => `test-results/papers/${name}.pdf`));
  await expect(page.getByText(/^Indexed/)).toHaveCount(names.length);
}

test("a wrong password is explained", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Email").fill("nobody@example.com");
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByRole("alert")).toHaveText("The email or password is incorrect.");
  await expectAccessible(page);
});

test("from a PDF to a checked answer, a comparison and a review", async ({ page }) => {
  await register(page, "Ada");
  await expectAccessible(page);
  await uploadPapers(page, "one", "two");
  await expectAccessible(page);

  await test.step("ask a question and open its evidence in the paper", async () => {
    await visit(page, "Research Desk");
    await page.getByLabel("Research question").fill("What recall did the forest reach?");
    await page.getByRole("button", { name: "Open in Room" }).click();
    await expect(page.getByText(/Research note · Grounded in 1 passage/)).toBeVisible();
    await expect(page.getByText("Support 0.950")).toBeVisible();
    await expectAccessible(page);
    await page.getByRole("button", { name: "Save note" }).click();
    await expect(page.getByRole("button", { name: "Saved" })).toBeVisible();
    await page.getByRole("region", { name: "Evidence" }).getByRole("link", { name: /^p/ }).first().click();
    await expect(page.locator(".quoted").first()).toBeAttached();
    await expect(page.getByRole("button", { name: "Delete", exact: true })).toBeVisible();
    await expectAccessible(page);
  });

  await test.step("compare both papers", async () => {
    await visit(page, "Comparisons");
    await page.getByRole("button", { name: "Select papers" }).click();
    for (const box of await page.getByRole("dialog").getByRole("checkbox").all()) await box.check();
    await page.getByRole("button", { name: "Show comparison" }).click();
    await expect(page.getByRole("link", { name: /The forest reached a recall of 0.81/ })).toHaveCount(2);
    await page.getByRole("button", { name: "Copy Markdown table" }).click();
    await expect(page.getByRole("button", { name: "Copied" })).toBeVisible();
    expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("| Key findings | The forest");
    await expectAccessible(page);
  });

  await test.step("write, edit, verify and export a review", async () => {
    await visit(page, "Literature Reviews");
    await page.getByRole("button", { name: "New review" }).click();
    await page.getByLabel("Research question").fill("How well does card fraud detection work?");
    await page.getByRole("button", { name: "Write a draft" }).click();
    await expect(page.getByText("All statements supported")).toBeVisible();
    const statement = page.getByRole("textbox", { name: "Statement" }).first();
    await statement.fill("An edited statement.");
    await statement.blur();
    await expect(page.getByText("1 edited statement unchecked")).toBeVisible();
    await page.getByRole("button", { name: "Verify citations" }).click();
    await expect(page.getByText("All statements supported")).toBeVisible();
    const waiting = page.waitForEvent("download");
    await page.getByRole("button", { name: "Export LaTeX" }).click();
    const latex = await readFile(await (await waiting).path(), "utf8");
    expect(latex).toContain("An edited statement. \\cite{");
    await expectAccessible(page);
  });

  await test.step("explore the graph", async () => {
    await visit(page, "Knowledge Map");
    const method = page.getByRole("button", { name: /^(Method|Dataset|Paper): / }).first();
    await method.focus();
    await method.press("Enter");
    await expect(page.getByRole("heading", { name: /Connected entities/ })).toBeVisible();
    await expectAccessible(page);
    await visit(page, "Experiments");
    await expect(page.getByRole("heading", { name: "Retrieval Experiment Lab" })).toBeVisible();
    await expectAccessible(page);
  });
});

test("papers stay private until they are shared", async ({ page, browser }) => {
  await register(page, "Owner");
  await uploadPapers(page, "one");
  const other = await (await browser.newContext()).newPage();
  await register(other, "Reader");
  await visit(other, "My Papers");
  await expect(other.getByText("Upload a PDF to start your library.")).toBeVisible();

  const address = await other.evaluate(async () => {
    const me = (await (await fetch("/api/auth/me")).json()) as { email: string };
    return me.email;
  });
  await page.getByRole("heading", { level: 2 }).getByRole("link").first().click();
  await page.getByRole("button", { name: "Details and sharing" }).click();
  await page.getByLabel("Reader's email").fill(address);
  await page.getByRole("button", { name: "Share" }).click();
  await expect(page.getByRole("listitem").filter({ hasText: address })).toBeVisible();

  await other.reload();
  await expect(other.getByText(/^Indexed/)).toHaveCount(1);
  await other.getByRole("button", { name: "Sign out" }).click();
  await expect(other.getByRole("heading", { name: "Sign in" })).toBeVisible();
});
