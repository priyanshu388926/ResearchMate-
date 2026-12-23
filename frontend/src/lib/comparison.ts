import type { Schemas } from "../api/client";
import { authorYear, titleOf } from "./format";

type Facts = Schemas["PaperFacts"];
type Kind = Schemas["EntityKind"];

export const DIMENSIONS: { name: string; kinds: Kind[]; isList: boolean }[] = [
  { name: "Methodology", kinds: ["approach"], isList: false },
  { name: "Methods and models", kinds: ["method", "model"], isList: true },
  { name: "Datasets", kinds: ["dataset"], isList: true },
  { name: "Experimental results", kinds: ["metric"], isList: false },
  { name: "Limitations", kinds: ["limitation"], isList: false },
  { name: "Key findings", kinds: ["finding"], isList: false },
];

/** The best supported facts first. Lists show what the paper mentions most. */
export const factsFor = (paper: Facts, kinds: readonly Kind[], limit = 8) =>
  paper.facts
    .filter((fact) => kinds.includes(fact.kind))
    // A metric without a value only says that it was mentioned.
    .filter((fact) => fact.kind !== "metric" || fact.extractor === "language_model")
    .sort((a, b) => b.mentions - a.mentions || (b.support ?? 0) - (a.support ?? 0))
    .slice(0, limit);

const cell = (text: string) => text.replace(/\|/g, "\\|").replace(/\s+/g, " ");

export function toMarkdownTable(papers: readonly Facts[]): string {
  const row = (cells: string[]) => `| ${cells.join(" | ")} |`;
  return [
    row(["Dimension", ...papers.map((p) => cell(`${titleOf(p)}, ${authorYear(p)}`))]),
    row(["---", ...papers.map(() => "---")]),
    ...DIMENSIONS.map(({ name, kinds }) =>
      row([
        name,
        ...papers.map(
          (paper) =>
            factsFor(paper, kinds)
              .map((fact) => cell(`${fact.name} (p. ${fact.page_start})`))
              .join("; ") || "not found",
        ),
      ]),
    ),
  ].join("\n");
}
