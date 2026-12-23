import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { reviewQuery, reviewsQuery } from "../api/queries";
import { Button, Card, Problem } from "../components/ui";
import { citedPapers, download, slug, toBibtex, toLatex, toMarkdown, toRis } from "../lib/bibliography";
import { authorYear, clock, explain, plural, relativeDay, titleOf } from "../lib/format";

type ReviewView = Schemas["ReviewView"];
type Statement = Schemas["Statement"];

const holds = (statement: Statement) =>
  statement.citations.some((c) => c.check === "valid" || (statement.kind === "interpretation" && c.check === "related"));

export function Review() {
  const { id = "" } = useParams();
  const client = useQueryClient();
  const navigate = useNavigate();
  const { data: review, error } = useQuery(reviewQuery(id));
  const [isSure, setIsSure] = useState(false);
  const path = { review_id: id };
  const store = (next: ReviewView) => {
    client.setQueryData(reviewQuery(id).queryKey, next);
    void client.invalidateQueries({ queryKey: reviewsQuery.queryKey, exact: true });
  };
  const save = useMutation({
    // One after the other, so that a slow save cannot overwrite a later one.
    scope: { id: `review-${id}` },
    mutationFn: (body: Schemas["ReviewEdit"]) => unwrap(api.PUT("/reviews/{review_id}", { params: { path }, body })),
    onSuccess: store,
  });
  const verify = useMutation({
    mutationFn: () => unwrap(api.POST("/reviews/{review_id}/verify", { params: { path } })),
    onSuccess: store,
  });
  const remove = useMutation({
    mutationFn: () => unwrap(api.DELETE("/reviews/{review_id}", { params: { path } })),
    onSuccess: async () => {
      void navigate("/reviews");
      await client.invalidateQueries({ queryKey: reviewsQuery.queryKey, exact: true });
    },
  });
  if (!review) return <div className="p-8"><Problem error={error} /></div>;

  const isRunning = review.status === "running";
  const editable = !isRunning && !review.sections.some((section) => section.withheld);
  const statements = review.sections.flatMap((section) => section.statements);
  const words = statements.reduce((sum, s) => sum + s.text.split(/\s+/).length, 0);
  const unchecked = statements.filter((s) => !s.checked).length;
  const unsupported = statements.filter((s) => s.checked && !holds(s)).length;
  const number = new Map(review.references.map((paper, i) => [paper.id, i + 1]));

  const edit = (change: { title?: string; section?: string; heading?: string; statement?: string; text?: string }) => {
    // Read the newest version: an earlier save may have finished since this was rendered.
    const now = client.getQueryData(reviewQuery(id).queryKey) ?? review;
    save.mutate({
      title: change.title ?? now.title,
      sections: now.sections.map((section) => ({
        id: section.id,
        heading: section.id === change.section ? (change.heading ?? section.heading) : section.heading,
        statements: section.statements.map((s) => ({
          id: s.id,
          text: s.id === change.statement ? (change.text ?? s.text) : s.text,
        })),
      })),
    });
  };
  const name = slug(review.title);
  const exports: [string, () => void][] = [
    ["BibTeX (.bib)", () => { download(`${name}.bib`, toBibtex(review.references)); }],
    ["Markdown", () => { download(`${name}.md`, toMarkdown(review), "text/markdown"); }],
    ["LaTeX (.tex)", () => { download(`${name}.tex`, toLatex(review)); }],
    ["RIS (.ris)", () => { download(`${name}.ris`, toRis(review.references)); }],
  ];

  return (
    <div className="grid md:h-full lg:grid-cols-[250px_minmax(0,1fr)_280px]">
      <section aria-label="Outline" className="flex min-h-0 flex-col justify-between gap-6 overflow-y-auto px-5 py-6">
        <div>
          <Link to="/reviews" className="type-mono text-soft hover:underline">All reviews</Link>
          <h2 className="mt-1 mb-4 type-title">Document outline</h2>
          <ol className="flex flex-col gap-1">
            {review.sections.map((section, i) => (
              <li key={section.id}>
                <a href={`#${section.id}`} className="block rounded-xs px-2.5 py-2 type-small text-soft hover:bg-paper hover:text-ink">
                  {i + 1}. {section.heading}
                </a>
              </li>
            ))}
            <li><a href="#references" className="block rounded-xs px-2.5 py-2 type-small text-soft hover:bg-paper hover:text-ink">References ({review.references.length})</a></li>
          </ol>
        </div>
        <div className="border-t border-line pt-4 type-mono text-soft">
          <p>{plural(words, "word")} · {plural(review.references.length, "source")}</p>
          <p className={unchecked || unsupported ? "text-clay" : "text-olive-dark"}>
            {isRunning
              ? "Still writing"
              : unsupported
                ? `${plural(unsupported, "statement")} not supported`
                : unchecked
                  ? `${plural(unchecked, "edited statement")} unchecked`
                  : statements.length
                    ? "All statements supported"
                    : "No statements"}
          </p>
        </div>
      </section>

      <section aria-label="Draft" className="flex min-h-0 flex-col border-x border-line bg-paper">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-8 py-4">
          <p className="type-mono text-soft" aria-live="polite">
            {save.isPending ? "Saving…" : `Edited ${relativeDay(review.updated_at)}, ${clock(review.updated_at)} · Saved automatically`}
          </p>
          <div className="flex gap-2">
            <Button
              look="quiet"
              className="type-label-sm"
              onClick={() => {
                if (isSure) remove.mutate();
                else setIsSure(true);
              }}
            >
              {isSure ? "Delete this review" : "Delete"}
            </Button>
            <Button className="type-label-sm" disabled={isRunning || verify.isPending} onClick={() => { verify.mutate(); }}>
              {verify.isPending ? "Checking…" : "Verify citations"}
            </Button>
            <Button look="primary" className="type-label-sm" disabled={isRunning} onClick={exports[2]?.[1]}>Export LaTeX</Button>
          </div>
        </header>
        <div className="min-h-0 flex-1 overflow-y-auto px-8 py-9">
          <div className="mx-auto max-w-[640px]">
            <Problem error={save.error ?? verify.error ?? remove.error} />
            {review.status === "failed" && <Problem error={new Error(explain(review.error_code))} />}
            <p className="type-mono text-clay">Literature review · Synthesis draft</p>
            <h1 className="mt-1 mb-8 border-b border-line pb-6 type-headline-lg">
              <Editable label="Title" text={review.title} enabled={editable} onSave={(title) => { edit({ title }); }} />
            </h1>
            {isRunning && review.sections.length === 0 && <p role="status" className="type-mono text-clay">Planning the sections…</p>}
            {review.sections.map((section, i) => (
              <section key={section.id} id={section.id} className="mb-9 scroll-mt-6">
                <h2 className="mb-3 type-headline-md">
                  {i + 1}.{" "}
                  <Editable label="Heading" text={section.heading} enabled={editable} onSave={(heading) => { edit({ section: section.id, heading }); }} />
                </h2>
                {section.status === "running" && <p role="status" className="type-mono text-clay">Reading the papers for this section…</p>}
                {section.status !== "running" && section.statements.length === 0 && (
                  <p className="type-prose text-soft">The papers do not contain enough evidence for this section.</p>
                )}
                {section.withheld && <p className="type-small text-soft">Part of this section is hidden because you no longer have access to a paper it used.</p>}
                <p className="type-prose">
                  {section.statements.map((statement) => (
                    <span key={statement.id}>
                      <Editable
                        label="Statement"
                        text={statement.text}
                        enabled={editable}
                        mayBeEmpty
                        className={!statement.checked ? "bg-clay-pale" : holds(statement) ? "" : "bg-error-pale"}
                        onSave={(text) => { edit({ statement: statement.id, text }); }}
                      />{" "}
                      {citedPapers(statement, review.references).map((paper) => {
                        const citation = statement.citations.find((c) => c.document_id === paper.id);
                        return (
                          <Link
                            key={paper.id}
                            to={`/papers/${paper.id}?page=${citation?.page_start ?? 1}&quote=${encodeURIComponent(citation?.quote ?? "")}`}
                            title={`“${citation?.quote}” (${authorYear(paper)}, p. ${citation?.page_start})`}
                            className="type-mono text-clay hover:underline"
                          >
                            [{number.get(paper.id)}]
                          </Link>
                        );
                      })}{" "}
                    </span>
                  ))}
                </p>
              </section>
            ))}
          </div>
        </div>
      </section>

      <section id="references" aria-label="Citations" className="overflow-y-auto px-5 py-6">
        <div className="mb-4 flex items-baseline justify-between border-b border-line pb-3">
          <h2 className="type-headline-sm">Citations</h2>
          <span className="type-mono text-soft">{plural(review.references.length, "paper")}</span>
        </div>
        <ol className="flex flex-col gap-3">
          {review.references.map((paper, i) => (
            <li key={paper.id}>
              <Card className="p-4">
                <p className="type-mono text-clay">[{i + 1}] {authorYear(paper)}</p>
                <Link to={`/papers/${paper.id}`} className="mt-1 block type-small hover:underline">{titleOf(paper)}</Link>
              </Card>
            </li>
          ))}
        </ol>
        <h3 className="mt-6 mb-3 border-t border-line pt-4 type-label-sm">Export bibliography and draft</h3>
        <div className="grid grid-cols-2 gap-2">
          {exports.map(([label, run]) => (
            <Button key={label} className="type-mono" disabled={isRunning} onClick={run}>{label}</Button>
          ))}
        </div>
      </section>
    </div>
  );
}

/** Text that is edited in place and saved when the cursor leaves it. */
function Editable({
  label,
  text,
  enabled,
  mayBeEmpty = false,
  className = "",
  onSave,
}: {
  label: string;
  text: string;
  enabled: boolean;
  mayBeEmpty?: boolean;
  className?: string;
  onSave: (text: string) => void;
}) {
  if (!enabled) return <span className={className}>{text}</span>;
  return (
    <span
      key={text}
      role="textbox"
      tabIndex={0}
      aria-label={label}
      contentEditable="plaintext-only"
      suppressContentEditableWarning
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          event.currentTarget.blur();
        }
      }}
      onBlur={(event) => {
        const next = event.currentTarget.innerText.replace(/\s+/g, " ").trim();
        if (next === text) return;
        if (!next && !mayBeEmpty) event.currentTarget.innerText = text;
        else onSave(next);
      }}
      className={`rounded-xs hover:bg-low focus:bg-low focus:outline-none ${className}`}
    >
      {text}
    </span>
  );
}
