import { readable, type Placed } from "./layout";
import { expect, test } from "vitest";
import type { Schemas } from "../api/client";
import { citationKeys, escapeLatex, toBibtex, toLatex, toMarkdown, toRis } from "./bibliography";
import { toMarkdownTable } from "./comparison";
import { pages, relativeDay, shortAuthors } from "./format";
import { findQuote } from "./quote";

const paper = (id: string, title: string): Schemas["PaperSummary"] => ({
  id,
  title,
  filename: "p.pdf",
  authors: ["Yingtong Dou", "Philip S. Yu"],
  year: 2020,
});
const one = paper("1", "Enhancing 50% & more");
const two = paper("2", "Enhancing others");

test("a quote is found across line breaks, hyphens and ligatures", () => {
  expect(findQuote(["We ﬁrst de-", "vise a", "measure.", "Then"], "first devise a measure")).toEqual([0, 1, 2]);
  expect(findQuote(["Something else"], "first devise")).toEqual([]);
  expect(findQuote(["text"], "")).toEqual([]);
});

test("a quote that continues on the next page is marked up to the end of the page", () => {
  const start = "a sentence that is long enough to be recognised by its beginning alone";
  expect(findQuote(["before", start], `${start} and continues on the following page`)).toEqual([1]);
});

test("citation keys are unique", () => {
  expect([...citationKeys([one, two]).values()]).toEqual(["dou2020enhancing", "dou2020enhancing2"]);
});

test("special characters are escaped for LaTeX", () => {
  expect(escapeLatex("50% of a_b \\ {x}")).toBe("50\\% of a\\_b \\textbackslash{} \\{x\\}");
  expect(toBibtex([one])).toContain("title = {{Enhancing 50\\% \\& more}}");
});

test("a review is exported with its citations and references", () => {
  const review = {
    title: "Fraud",
    references: [one, two],
    sections: [
      { heading: "Results", statements: [{ text: "It works.", citations: [{ document_id: "2" }, { document_id: "2" }] }] },
    ],
  } as unknown as Schemas["ReviewView"];
  expect(toMarkdown(review)).toContain("## Results\n\nIt works. [2]");
  expect(toMarkdown(review)).toContain("2. Yingtong Dou, Philip S. Yu (2020). *Enhancing others*.");
  expect(toLatex(review)).toContain("It works. \\cite{dou2020enhancing2}");
  expect(toRis([one])).toContain("AU  - Philip S. Yu\nPY  - 2020");
});

test("a comparison lists facts with pages and escapes table characters", () => {
  const facts = [
    {
      document_id: "1",
      title: "A|B",
      authors: [],
      year: null,
      facts: [{ kind: "finding", name: "It\nworks", page_start: 3, mentions: 1, support: 0.9, extractor: "language_model" }],
    },
  ] as unknown as Schemas["PaperFacts"][];
  const table = toMarkdownTable(facts);
  expect(table).toContain("A\\|B");
  expect(table).toContain("| Key findings | It works (p. 3) |");
  expect(table).toContain("| Datasets | not found |");
});

test("names, pages and days are shortened", () => {
  expect(shortAuthors(["Dou, Yingtong", "Philip S. Yu"])).toBe("Dou and Yu");
  expect(shortAuthors(["A B", "C D", "E F"])).toBe("B et al.");
  expect([pages(3, 3), pages(3, 4), pages(null)]).toEqual(["p. 3", "pp. 3–4", ""]);
  const now = new Date(2026, 11, 23, 9);
  expect(relativeDay(new Date(2026, 11, 22, 23).toISOString(), now)).toBe("Yesterday");
  expect(relativeDay(new Date(2025, 0, 2).toISOString(), now)).toBe("2 Jan 2025");
});

test("the map hides names that would cover a better connected one", () => {
  const node = (id: string, x: number, degree: number) =>
    ({ id, name: `Method ${id}`, kind: "method", x, y: 0, degree }) as unknown as Placed;
  expect(readable([node("a", 0, 1), node("b", 5, 9), node("c", 300, 1)])).toEqual(new Set(["b", "c"]));
});
