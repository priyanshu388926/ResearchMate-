/** Turns a literature review into files for other tools. */
import type { Schemas } from "../api/client";
import { authorYear, surname, titleOf } from "./format";

type Review = Schemas["ReviewView"];
type Paper = Schemas["PaperSummary"];

const ascii = (text: string) => text.normalize("NFKD").replace(/[^\w]/g, "");

/** Unique keys such as "dou2020enhancing", in the order of the papers. */
export function citationKeys(papers: readonly Paper[]): Map<string, string> {
  const used = new Set<string>();
  const keys = new Map<string, string>();
  for (const paper of papers) {
    const word = titleOf(paper).split(/\W+/).find((w) => w.length > 3) ?? "paper";
    const base = ascii(`${surname(paper.authors[0] ?? "anon")}${paper.year ?? ""}${word}`).toLowerCase();
    let key = base;
    for (let n = 2; used.has(key); n++) key = `${base}${n}`;
    used.add(key);
    keys.set(paper.id, key);
  }
  return keys;
}

const LATEX: Record<string, string> = {
  "\\": "\\textbackslash{}",
  "~": "\\textasciitilde{}",
  "^": "\\textasciicircum{}",
};
export const escapeLatex = (text: string) =>
  text.replace(/[\\~^]|[&%$#_{}]/g, (c) => LATEX[c] ?? `\\${c}`);

export function toBibtex(papers: readonly Paper[]): string {
  const keys = citationKeys(papers);
  return papers
    .map((paper) => {
      const fields = [
        ["title", `{${escapeLatex(titleOf(paper))}}`],
        ["author", paper.authors.map(escapeLatex).join(" and ")],
        ["year", paper.year?.toString() ?? ""],
      ].filter(([, value]) => value);
      return `@misc{${keys.get(paper.id)},\n${fields.map(([k, v]) => `  ${k} = {${v}}`).join(",\n")}\n}\n`;
    })
    .join("\n");
}

export const toRis = (papers: readonly Paper[]) =>
  papers
    .map((paper) =>
      [
        "TY  - GEN",
        `TI  - ${titleOf(paper)}`,
        ...paper.authors.map((author) => `AU  - ${author}`),
        ...(paper.year ? [`PY  - ${paper.year}`] : []),
        "ER  - ",
      ].join("\n"),
    )
    .join("\n\n") + "\n";

/** The papers behind a statement, once each, in the order of the reference list. */
export function citedPapers(statement: Schemas["Statement"], papers: readonly Paper[]): Paper[] {
  const ids = new Set(statement.citations.map((citation) => citation.document_id));
  return papers.filter((paper) => ids.has(paper.id));
}

export function toMarkdown(review: Review): string {
  const number = new Map(review.references.map((paper, i) => [paper.id, i + 1]));
  const sections = review.sections.map((section) => {
    const text = section.statements
      .map((s) => {
        const marks = citedPapers(s, review.references).map((p) => `[${number.get(p.id)}]`).join("");
        return marks ? `${s.text} ${marks}` : s.text;
      })
      .join(" ");
    return `## ${section.heading}\n\n${text}`;
  });
  const references = review.references.map(
    (p, i) => `${i + 1}. ${p.authors.join(", ")}${p.year ? ` (${p.year})` : ""}. *${titleOf(p)}*.`,
  );
  return [`# ${review.title}`, ...sections, `## References\n\n${references.join("\n")}`].join("\n\n") + "\n";
}

export function toLatex(review: Review): string {
  const keys = citationKeys(review.references);
  const sections = review.sections.map((section) => {
    const text = section.statements
      .map((s) => {
        const cited = citedPapers(s, review.references).map((p) => keys.get(p.id));
        return escapeLatex(s.text) + (cited.length ? ` \\cite{${cited.join(",")}}` : "");
      })
      .join(" ");
    return `\\section{${escapeLatex(section.heading)}}\n${text}`;
  });
  const items = review.references.map(
    (p) => `\\bibitem{${keys.get(p.id)}} ${escapeLatex(authorYear(p))}. \\emph{${escapeLatex(titleOf(p))}}.`,
  );
  return [
    "\\documentclass{article}\n\\usepackage[utf8]{inputenc}\n\\begin{document}",
    `\\title{${escapeLatex(review.title)}}\n\\maketitle`,
    ...sections,
    `\\begin{thebibliography}{99}\n${items.join("\n")}\n\\end{thebibliography}`,
    "\\end{document}\n",
  ].join("\n\n");
}

export function download(name: string, text: string, type = "text/plain"): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = Object.assign(document.createElement("a"), { href: url, download: name });
  link.click();
  URL.revokeObjectURL(url);
}

export const slug = (text: string) =>
  text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "review";
