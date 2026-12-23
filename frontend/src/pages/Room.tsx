import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { conversationQuery, conversationsQuery, notesQuery, reviewsQuery, usePapers } from "../api/queries";
import { matches } from "../components/PaperPicker";
import { Button, Card, Empty, field, Problem, textLink } from "../components/ui";
import { useAsk } from "../lib/ask";
import { authorYear, clock, explain, milliseconds, pages, plural, titleOf } from "../lib/format";

type Run = Schemas["RunView"];
type Claim = Schemas["Claim"];
type Citation = Schemas["Citation"];

const PRESETS: [Schemas["QuestionBody"]["preset"] & string, string][] = [
  ["hybrid_rerank", "Hybrid + rerank"],
  ["hybrid_rerank_graph", "Hybrid + rerank + graph"],
  ["hybrid", "Hybrid"],
  ["dense", "Vector only"],
  ["bm25", "BM25 only"],
];

function describe({ retrieval, mode }: Run["settings"]): string {
  const parts = [
    retrieval.bm25_weight && retrieval.dense_weight ? "Hybrid" : retrieval.bm25_weight ? "BM25" : "Vector",
    ...(retrieval.rerank ? ["Rerank"] : []),
    ...(retrieval.graph_weight ? ["Graph"] : []),
  ];
  return `${parts.join(" + ")} · ${mode === "agents" ? "Research agents" : "Direct"}`;
}

/** The different passages that an answer cites, numbered in order of appearance. */
function citedPassages(run: Run | undefined): Citation[] {
  const found = new Map<string, Citation>();
  for (const claim of run?.result?.answer.claims ?? [])
    for (const citation of claim.citations)
      if (citation.chunk_id && ["valid", "related"].includes(citation.check))
        found.set(citation.chunk_id, found.get(citation.chunk_id) ?? citation);
  return [...found.values()];
}

export function Room() {
  const { id } = useParams();
  const state = useLocation().state as { papers?: string[] } | null;
  // A new conversation starts with fresh choices.
  return <Session key={id ?? "new"} id={id} initialPapers={state?.papers ?? []} />;
}

function Session({ id, initialPapers }: { id?: string; initialPapers: string[] }) {
  const navigate = useNavigate();
  const papers = usePapers().filter((paper) => paper.status === "ready");
  const { data: conversations = [] } = useQuery(conversationsQuery);
  const { data: runs = [], error } = useQuery({ ...conversationQuery(id ?? ""), enabled: Boolean(id) });
  const [selected, setSelected] = useState(initialPapers);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<"direct" | "agents">("direct");
  const [preset, setPreset] = useState(PRESETS[0]?.[0] ?? "hybrid_rerank");
  const [chosenRun, setChosenRun] = useState<string>();
  const [marked, setMarked] = useState<string | null>(null);
  const ask = useAsk();
  const run = runs.find((r) => r.id === chosenRun) ?? runs.at(-1);
  const evidence = citedPassages(run);
  const isRunning = runs.some((r) => r.status === "running");
  const sendToReview = useSendToReview();

  return (
    <div className="grid md:h-full lg:grid-cols-[260px_minmax(0,1fr)_320px]">
      <Corpus papers={papers} selected={selected} onChange={setSelected} />

      <section aria-label="Conversation" className="flex min-h-0 flex-col border-x border-line bg-paper">
        <header className="flex items-start justify-between gap-4 border-b border-line px-8 py-5">
          <div className="min-w-0">
            <h1 className="type-headline-sm">{runs[0]?.question ?? "New research session"}</h1>
            <p className="type-mono text-soft">
              {run ? `${plural(evidence.length, "passage")} cited · ${describe(run.settings)}` : "Answers cite the papers you select"}
            </p>
            <label className="mt-2 flex items-center gap-2 type-mono text-soft">
              Session
              <select
                value={id ?? ""}
                onChange={(event) => void navigate(`/room/${event.target.value}`)}
                className="max-w-60 truncate rounded-xs border border-line bg-paper px-1.5 py-0.5"
              >
                <option value="">New session</option>
                {conversations.map((c) => (
                  <option key={c.id} value={c.id}>{c.title}</option>
                ))}
              </select>
            </label>
          </div>
          <Button
            className="shrink-0 type-label-sm"
            disabled={!run?.result?.answer.claims.length || sendToReview.isPending}
            onClick={() => {
              if (run) sendToReview.mutate(run);
            }}
          >
            Send to Review
          </Button>
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-8 py-7">
          <Problem error={error ?? sendToReview.error} />
          {!id && (
            <Empty>
              Ask a question below. Every statement in the answer is checked against the passage it
              cites, and unsupported statements are removed.
            </Empty>
          )}
          <div className="flex flex-col gap-10">
            {runs.map((r) => (
              <Exchange
                key={r.id}
                run={r}
                marked={marked}
                onMark={(chunk) => {
                  setChosenRun(r.id);
                  setMarked(chunk);
                }}
              />
            ))}
          </div>
        </div>

        <form
          className="border-t border-line bg-low px-6 py-4"
          onSubmit={(event) => {
            event.preventDefault();
            ask.mutate(
              {
                question,
                mode,
                preset,
                conversation_id: id ?? null,
                filters: selected.length ? { document_ids: selected } : {},
              },
              {
                onSuccess: () => {
                  setQuestion("");
                  setChosenRun(undefined);
                },
              },
            );
          }}
        >
          <Problem error={ask.error} />
          <div className="flex gap-3">
            <textarea
              aria-label="Question"
              rows={2}
              required
              maxLength={2000}
              value={question}
              placeholder={
                selected.length
                  ? `Ask about ${plural(selected.length, "selected paper")}…`
                  : "Ask about all your papers…"
              }
              onChange={(event) => { setQuestion(event.target.value); }}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
              className={`resize-none ${field}`}
            />
            <Button look="primary" type="submit" disabled={ask.isPending || isRunning}>
              Ask
            </Button>
          </div>
          <div className="mt-2 flex flex-wrap gap-4 type-mono text-soft">
            <label>
              Mode{" "}
              <select
                value={mode}
                onChange={(event) => {
                  const next = event.target.value as typeof mode;
                  setMode(next);
                  setPreset(next === "agents" ? "hybrid_rerank_graph" : "hybrid_rerank");
                }}
                className="rounded-xs border border-line bg-paper px-1.5 py-0.5"
              >
                <option value="direct">Direct answer</option>
                <option value="agents">Research agents (slower)</option>
              </select>
            </label>
            <label>
              Retrieval{" "}
              <select
                value={preset}
                onChange={(event) => { setPreset(event.target.value as typeof preset); }}
                className="rounded-xs border border-line bg-paper px-1.5 py-0.5"
              >
                {PRESETS.map(([value, name]) => (
                  <option key={value} value={value}>{name}</option>
                ))}
              </select>
            </label>
          </div>
        </form>
      </section>

      <section aria-label="Evidence" className="overflow-y-auto px-5 py-6">
        <div className="mb-4 flex items-baseline justify-between border-b border-line pb-3">
          <h2 className="type-headline-sm">Evidence & Passages</h2>
          <span className="type-mono text-soft">{plural(evidence.length, "citation")}</span>
        </div>
        <div className="flex flex-col gap-4">
          {evidence.map((citation) => (
            <Evidence
              key={citation.chunk_id}
              citation={citation}
              isMarked={citation.chunk_id === marked}
              onMark={() => { setMarked(citation.chunk_id); }}
            />
          ))}
          {run?.status === "succeeded" && evidence.length === 0 && (
            <p className="type-small text-soft">This answer cites nothing.</p>
          )}
        </div>
        {run?.result && run.result.sources.length > 0 && (
          <details className="mt-6 type-small">
            <summary className="cursor-pointer type-label-sm text-soft">
              All {plural(run.result.sources.length, "passage")} the model read
            </summary>
            <ol className="mt-3 flex flex-col gap-3">
              {run.result.sources.map((source) => (
                <li key={source.chunk_id} className="border-l-2 border-line pl-3">
                  <Link
                    to={`/papers/${source.document_id}?page=${source.page_start}`}
                    className="type-mono text-clay hover:underline"
                  >
                    {authorYear(source)}, {pages(source.page_start, source.page_end)}
                  </Link>
                  <p className="line-clamp-3 text-soft">{source.text}</p>
                  <p className="type-mono text-soft">
                    {Object.entries(source.found_by)
                      .map(([name, rank]) => `${name} #${rank}`)
                      .join(" · ")}
                  </p>
                </li>
              ))}
            </ol>
          </details>
        )}
      </section>
    </div>
  );
}

function useSendToReview() {
  const client = useQueryClient();
  const navigate = useNavigate();
  return useMutation({
    mutationFn: (run: Run) =>
      unwrap(
        api.POST("/reviews", {
          body: {
            question: run.result?.resolved_question ?? run.question,
            title: "",
            document_ids: run.settings.filters.document_ids ?? null,
          },
        }),
      ),
    onSuccess: async (review) => {
      await client.invalidateQueries({ queryKey: reviewsQuery.queryKey, exact: true });
      void navigate(`/reviews/${review.id}`);
    },
  });
}

function Corpus({
  papers,
  selected,
  onChange,
}: {
  papers: Schemas["DocumentView"][];
  selected: string[];
  onChange: (ids: string[]) => void;
}) {
  const [filter, setFilter] = useState("");
  const focused = papers.find((paper) => paper.id === selected.at(-1));
  return (
    <section aria-label="Active corpus" className="flex min-h-0 flex-col px-5 py-6">
      <div className="mb-3 flex items-baseline justify-between">
        <h2 className="type-title">Active corpus</h2>
        {selected.length ? (
          <button type="button" className={textLink} onClick={() => { onChange([]); }}>
            Use all papers
          </button>
        ) : (
          <span className="type-mono text-soft">all {papers.length}</span>
        )}
      </div>
      <input
        type="search"
        aria-label="Filter papers"
        placeholder="Filter papers…"
        value={filter}
        onChange={(event) => { setFilter(event.target.value); }}
        className={`mb-3 ${field}`}
      />
      <ul className="flex max-h-72 min-h-0 flex-col gap-2 overflow-y-auto lg:max-h-none lg:flex-1">
        {papers
          .filter((paper) => matches(paper, filter))
          .map((paper) => {
            const checked = selected.includes(paper.id);
            return (
              <li key={paper.id}>
                <label
                  className={`flex cursor-pointer gap-2.5 rounded-sm border p-2.5 type-small ${checked ? "border-olive bg-paper" : "border-line hover:bg-low"}`}
                >
                  <input
                    type="checkbox"
                    className="mt-0.5 accent-olive"
                    checked={checked}
                    onChange={() => {
                      onChange(checked ? selected.filter((id) => id !== paper.id) : [...selected, paper.id]);
                    }}
                  />
                  <span className="min-w-0">
                    <span className="line-clamp-2">{titleOf(paper)}</span>
                    <span className="type-mono text-soft">
                      {[paper.year, paper.page_count && `${paper.page_count} pp.`].filter(Boolean).join(" · ")}
                    </span>
                  </span>
                </label>
              </li>
            );
          })}
      </ul>
      {focused && focused.outline.length > 0 && (
        <nav aria-label="Document outline" className="mt-4 max-h-64 overflow-y-auto border-t border-line pt-4">
          <h3 className="mb-2 type-label-sm text-soft">Document outline</h3>
          <ul>
            {focused.outline
              .filter((entry) => entry.path.length === 1)
              .map((entry, index) => (
                <li key={index}>
                  <Link
                    to={`/papers/${focused.id}?page=${entry.page}`}
                    className="block truncate rounded-xs px-2 py-1 type-small text-soft hover:bg-paper hover:text-ink"
                  >
                    {entry.path.at(-1)}
                  </Link>
                </li>
              ))}
          </ul>
        </nav>
      )}
    </section>
  );
}

const STEPS: Record<string, string> = {
  cache: "Reused an earlier answer",
  resolve_question: "Resolved the question",
  resolve: "Resolved the question",
  retrieve: "Searched the papers",
  assess: "Judged the evidence",
  analyse: "Compared the papers",
  write: "Wrote a draft",
  check: "Checked the citations",
  review: "Checked the citations",
  repair: "Repaired unsupported statements",
};

function Exchange({
  run,
  marked,
  onMark,
}: {
  run: Run;
  marked: string | null;
  onMark: (chunk: string | null) => void;
}) {
  const answer = run.result?.answer;
  const stated = answer?.claims.filter((claim) => claim.kind === "source") ?? [];
  const interpreted = answer?.claims.filter((claim) => claim.kind === "interpretation") ?? [];
  const numbers = new Map(citedPassages(run).map((c, i) => [c.chunk_id, i + 1]));
  const statement = (claim: Claim, index: number) => (
    <span key={index}>
      {claim.text}{" "}
      {claim.citations
        .filter((c) => numbers.has(c.chunk_id))
        .map((c, i) => (
          <button
            key={i}
            type="button"
            title={`${authorYear({ ...c, authors: c.authors })}, ${pages(c.page_start, c.page_end)}`}
            onClick={() => { onMark(c.chunk_id); }}
            className={`rounded-xs px-0.5 type-mono text-clay hover:underline ${marked === c.chunk_id ? "bg-clay-pale" : ""}`}
          >
            [{authorYear(c).replace(/[()]/g, "")}, {pages(c.page_start, c.page_end)}]
          </button>
        ))}{" "}
    </span>
  );
  return (
    <article>
      <p className="type-mono text-soft">Inquiry · {clock(run.created_at)}</p>
      <h2 className="mt-1 mb-5 border-b border-line pb-5 type-title text-[15px]">{run.question}</h2>

      {run.status === "running" && (
        <p role="status" className="type-mono text-clay">
          Working… {STEPS[run.steps.at(-1)?.name ?? ""] ?? "Reading the question"}
        </p>
      )}
      {run.status === "failed" && <Problem error={new Error(explain(run.error_code))} />}
      {answer && (
        <>
          <p className="mb-3 flex justify-between type-mono text-soft">
            <span>Research note · Grounded in {plural(numbers.size, "passage")}</span>
            {run.finished_at && <span>{clock(run.finished_at)}</span>}
          </p>
          {answer.status === "insufficient_evidence" && (
            <p className="type-prose">
              No answer to this question passed the evidence checks. The papers may not cover it, or the model may have missed it.
            </p>
          )}
          {stated.length > 0 && <p className="type-prose">{stated.map(statement)}</p>}
          {interpreted.length > 0 && (
            <div className="mt-5 rounded-sm border border-line bg-low p-4">
              <h3 className="mb-1 type-label-sm">Interpretation, not stated in the papers</h3>
              <p className="text-soft">{interpreted.map(statement)}</p>
            </div>
          )}
          {run.result?.withheld && (
            <p className="mt-4 type-small text-soft">
              Part of this answer is hidden because you no longer have access to a paper it used.
            </p>
          )}
          {run.result && run.result.unavailable.length > 0 && (
            <p className="mt-4 type-small text-error">
              Answered without: {run.result.unavailable.join(", ")}.
            </p>
          )}
          {answer.removed_claims.length > 0 && (
            <details className="mt-5 type-small text-soft">
              <summary className="cursor-pointer">
                {plural(answer.removed_claims.length, "statement")} removed as unsupported
              </summary>
              <ul className="mt-2 list-disc pl-5">
                {answer.removed_claims.map((claim, i) => (
                  <li key={i}>
                    <s>{claim.text}</s>{" "}
                    <span className="type-mono">
                      {[...new Set(claim.citations.map((c) => c.check.replaceAll("_", " ")))].join(", ") || "no citation"}
                    </span>
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
      {run.steps.length > 0 && (
        <details className="mt-3 type-small text-soft">
          <summary className="cursor-pointer">
            {plural(run.steps.length, "step")},{" "}
            {milliseconds(run.steps.reduce((sum, step) => sum + step.milliseconds, 0))}
            {answer && answer.usage.calls > 0 && (
              <>
                , {plural(answer.usage.input_tokens + answer.usage.output_tokens, "token")}
                {run.cost_usd !== null && `, $${run.cost_usd.toFixed(4)}`}
              </>
            )}
          </summary>
          <ol className="mt-2 flex flex-col gap-1 type-mono">
            {run.steps.map((step, i) => (
              <li key={i} className="flex flex-wrap justify-between gap-x-4">
                <span>
                  {step.agent && `${step.agent}: `}
                  {STEPS[step.name] ?? step.name}
                </span>
                <span>{milliseconds(step.milliseconds)}</span>
                <span className="w-full pl-3 text-soft">
                  {Object.entries(step.detail)
                    .map(([name, value]) => `${name} ${value}`)
                    .join(" · ")}
                </span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </article>
  );
}

function Evidence({
  citation,
  isMarked,
  onMark,
}: {
  citation: Citation;
  isMarked: boolean;
  onMark: () => void;
}) {
  const client = useQueryClient();
  const save = useMutation({
    mutationFn: () =>
      unwrap(
        api.POST("/notes", {
          body: {
            document_id: citation.document_id ?? "",
            page: citation.page_start ?? 1,
            title: citation.section_path.at(-1) || titleOf({ ...citation, authors: [] }),
            text: citation.quote,
            quote: citation.quote,
          },
        }),
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: notesQuery.queryKey }),
  });
  return (
    <Card className={`p-4 ${isMarked ? "border-olive" : ""}`} onMouseEnter={onMark}>
      <p className="flex justify-between gap-2 type-mono">
        <span className="text-clay">{authorYear({ ...citation, authors: citation.authors })}</span>
        <Link
          to={`/papers/${citation.document_id}?page=${citation.page_start}&quote=${encodeURIComponent(citation.quote)}`}
          className="shrink-0 text-soft hover:underline"
        >
          {pages(citation.page_start, citation.page_end)}
        </Link>
      </p>
      <blockquote className="mt-2 type-quote">“{citation.quote}”</blockquote>
      <p className="mt-3 flex justify-between border-t border-line pt-2.5 type-mono text-soft">
        <span title="Probability, from an entailment model, that this passage supports the statement.">
          {citation.support === null ? "Quoted" : `Support ${citation.support.toFixed(3)}`}
        </span>
        <button type="button" className={textLink} disabled={save.isPending || save.isSuccess} onClick={() => { save.mutate(); }}>
          {save.isSuccess ? "Saved" : save.isError ? "Try again" : "Save note"}
        </button>
      </p>
    </Card>
  );
}
