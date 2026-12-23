interface Named {
  title?: string | null;
  filename?: string;
  authors: readonly string[];
  year?: number | null;
}

export const titleOf = (paper: Named) => paper.title || paper.filename || "Untitled paper";

function surname(author: string): string {
  const [last] = author.split(",");
  return author.includes(",") ? (last ?? author).trim() : (author.trim().split(/\s+/).at(-1) ?? "");
}

export { surname };

/** "Dou et al." */
export function shortAuthors(authors: readonly string[]): string {
  const [first, second] = authors;
  if (!first) return "Unknown author";
  if (!second) return surname(first);
  return authors.length === 2 ? `${surname(first)} and ${surname(second)}` : `${surname(first)} et al.`;
}

export const authorYear = (paper: Named) =>
  `${paper.authors.length ? shortAuthors(paper.authors) : titleOf(paper)}${paper.year ? ` (${paper.year})` : ""}`;

export const pages = (start?: number | null, end?: number | null) =>
  !start ? "" : end && end !== start ? `pp. ${start}–${end}` : `p. ${start}`;

export const plural = (count: number, one: string, many = `${one}s`) =>
  `${count.toLocaleString("en")} ${count === 1 ? one : many}`;

const time = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });
const day = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short" });
const dayYear = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", year: "numeric" });

export const clock = (value: string) => time.format(new Date(value));

/** "Today", "Yesterday" or "18 Dec". */
export function relativeDay(value: string, now = new Date()): string {
  const date = new Date(value);
  const midnight = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const days = Math.round((midnight(now) - midnight(date)) / 86_400_000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return (date.getFullYear() === now.getFullYear() ? day : dayYear).format(date);
}

export const milliseconds = (value: number) =>
  value < 1000 ? `${Math.round(value)} ms` : `${(value / 1000).toFixed(1)} s`;

export const three = (value: number | null | undefined) =>
  value === null || value === undefined ? "n/a" : value.toFixed(3);

const ERRORS: Record<string, string> = {
  interrupted: "The server stopped before this was finished. Ask again.",
  timeout: "This took too long and was stopped. Try fewer papers or the direct mode.",
  model_not_configured: "No language model is configured. Set RM_LLM_PROVIDER in .env.",
  model_connection: "The language model cannot be reached. Check that it is running.",
  model_authentication: "The language model rejected the API key.",
  model_rate_limited: "The language model is receiving too many requests. Try again soon.",
  model_stopped_refusal: "The language model declined to answer this.",
  model_invalid_output: "The language model's reply could not be read. Ask again.",
  model_stopped_max_tokens: "The language model's reply was cut off. Ask a narrower question.",
  no_text_layer: "This PDF is a scan without text. Run text recognition on it first.",
  parse_timeout: "Reading this PDF took too long.",
  parser_crashed: "This PDF could not be read.",
  pdf_encrypted: "This PDF is password protected.",
  pdf_unreadable: "This PDF is damaged.",
  too_many_pages: "This PDF has too many pages.",
  too_many_attempts: "Processing failed several times.",
  file_too_large: "This file is too large.",
  not_a_pdf: "This is not a PDF file.",
};

export const explain = (code: string | null | undefined) =>
  ERRORS[code ?? ""] ?? `Something went wrong (${code ?? "unknown"}).`;
