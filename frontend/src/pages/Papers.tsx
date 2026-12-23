import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { collectionsQuery, papersQuery, readingsQuery } from "../api/queries";
import { Page } from "../components/Layout";
import { matches } from "../components/PaperPicker";
import { Button, Card, Empty, field, Meter, PageHeader, Problem, textLink } from "../components/ui";
import { explain, relativeDay, shortAuthors, titleOf } from "../lib/format";

type Paper = Schemas["DocumentView"];
type Reading = Schemas["ReadingView"];

const progress = (paper: Paper, reading?: Reading) =>
  reading?.finished_at ? 1 : paper.page_count ? (reading?.furthest_page ?? 0) / paper.page_count : 0;

function useReadingChange() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ id, ...body }: { id: string } & Schemas["ReadingChanges"]) =>
      unwrap(api.PATCH("/readings/{document_id}", { params: { path: { document_id: id } }, body })),
    onSettled: () => client.invalidateQueries({ queryKey: readingsQuery.queryKey }),
  });
}

export function Papers() {
  const [params, setParams] = useSearchParams();
  const { data: library, error } = useQuery(papersQuery);
  const { data: readings = [] } = useQuery(readingsQuery);
  const { data: collections = [] } = useQuery(collectionsQuery);
  const [text, setText] = useState("");
  const papers = library?.items ?? [];
  const topic = params.get("topic");
  const collection = collections.find((c) => c.id === params.get("collection"));
  const reading = new Map(readings.map((r) => [r.document_id, r]));
  const shown = papers.filter(
    (paper) =>
      (!topic || paper.topic === topic) &&
      (!collection || collection.document_ids.includes(paper.id)) &&
      matches(paper, text),
  );
  const chip = (active: boolean) =>
    `rounded-xs border px-3 py-1.5 type-label-sm ${active ? "border-olive bg-olive text-paper" : "border-line bg-paper hover:bg-low"}`;

  return (
    <Page>
      <PageHeader
        title={collection?.name ?? "My Papers"}
        below={collection?.description ?? "Your papers, their processing status and your reading progress."}
      >
        <Upload />
      </PageHeader>
      <Problem error={error} />
      <div className="mb-7 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap gap-2">
          <button type="button" className={chip(!topic && !collection)} onClick={() => { setParams({}); }}>
            All papers ({papers.length})
          </button>
          {library?.topics.map((name) => (
            <button
              key={name}
              type="button"
              className={chip(topic === name)}
              aria-pressed={topic === name}
              onClick={() => { setParams({ topic: name }); }}
            >
              {name}
            </button>
          ))}
        </div>
        <input
          type="search"
          aria-label="Filter papers"
          placeholder="Filter by title or author…"
          value={text}
          onChange={(event) => { setText(event.target.value); }}
          className={`sm:max-w-64 ${field}`}
        />
      </div>
      <div className="grid items-start gap-8 lg:grid-cols-[1fr_280px]">
        <div className="grid gap-5 sm:grid-cols-2">
          {shown.map((paper) => (
            <PaperCard key={paper.id} paper={paper} reading={reading.get(paper.id)} />
          ))}
          {library && shown.length === 0 && (
            <div className="sm:col-span-2">
              <Empty>{papers.length ? "No paper matches." : "Upload a PDF to start your library."}</Empty>
            </div>
          )}
        </div>
        <ReadingList papers={papers} readings={readings} />
      </div>
    </Page>
  );
}

function PaperCard({ paper, reading }: { paper: Paper; reading?: Reading }) {
  const change = useReadingChange();
  const client = useQueryClient();
  const retry = useMutation({
    mutationFn: () =>
      unwrap(api.POST("/documents/{document_id}/retry", { params: { path: { document_id: paper.id } } })),
    onSuccess: () => client.invalidateQueries({ queryKey: papersQuery.queryKey }),
  });
  const read = progress(paper, reading);
  const ready = paper.status === "ready";
  const status = ready ? "Indexed" : paper.status === "failed" ? "Failed" : (paper.job?.stage ?? "Waiting");
  return (
    <Card className="flex flex-col">
      <p className="flex justify-between type-mono text-soft">
        <span className={ready ? "" : "text-clay capitalize"}>
          {[status, paper.year].filter(Boolean).join(" · ")}
        </span>
        {ready && <span>{Math.round(read * 100)}% read</span>}
      </p>
      <h2 className="mt-1.5 type-headline-sm">
        <Link to={`/papers/${paper.id}`} className="hover:underline">
          {titleOf(paper)}
        </Link>
      </h2>
      <p className="mt-1 mb-4 type-small text-soft">
        {paper.authors.slice(0, 4).join(", ")}
        {paper.authors.length > 4 && " et al."}
      </p>
      <div className="mt-auto">
        {paper.status === "failed" ? (
          <p className="mb-2 type-small text-error">
            {explain(paper.job?.error_code)}{" "}
            {paper.is_owner && (
              <button type="button" className="underline" onClick={() => { retry.mutate(); }}>
                Try again
              </button>
            )}
          </p>
        ) : (
          <Meter value={read} label={`Reading progress of ${titleOf(paper)}`} />
        )}
        <p className="mt-2.5 flex items-center justify-between gap-3 border-t border-line pt-2.5">
          <span className="truncate type-small text-soft">{paper.topic}</span>
          <span className="flex shrink-0 gap-3">
            <button
              type="button"
              className={textLink}
              onClick={() => { change.mutate({ id: paper.id, queued: !reading?.queued_at }); }}
            >
              {reading?.queued_at ? "Unlist" : "Read later"}
            </button>
            {ready && (
              <Link to="/room" state={{ papers: [paper.id] }} className={textLink}>
                Open in Room
              </Link>
            )}
          </span>
        </p>
      </div>
    </Card>
  );
}

function ReadingList({ papers, readings }: { papers: Paper[]; readings: Reading[] }) {
  const navigate = useNavigate();
  const change = useReadingChange();
  const [selected, setSelected] = useState<string[]>([]);
  const byId = new Map(papers.map((paper) => [paper.id, paper]));
  const queue = readings
    .filter((r) => r.queued_at && byId.has(r.document_id))
    .sort((a, b) => (a.queued_at ?? "").localeCompare(b.queued_at ?? ""));
  return (
    <Card className="lg:sticky lg:top-6">
      <div className="flex items-baseline justify-between border-b border-line pb-3">
        <h2 className="type-headline-sm">Reading list</h2>
        <span className="type-mono text-soft">{queue.length} queued</span>
      </div>
      {queue.length === 0 && (
        <p className="py-4 type-small text-soft">Choose “Read later” on a paper to queue it here.</p>
      )}
      <ul className="divide-y divide-line">
        {queue.map((item) => {
          const paper = byId.get(item.document_id);
          if (!paper) return null;
          return (
            <li key={paper.id} className="flex items-start gap-3 py-3">
              <input
                type="checkbox"
                aria-label={`Select ${titleOf(paper)}`}
                className="mt-1 accent-olive"
                checked={selected.includes(paper.id)}
                onChange={(event) => {
                  setSelected(
                    event.target.checked
                      ? [...selected, paper.id]
                      : selected.filter((id) => id !== paper.id),
                  );
                }}
              />
              <div>
                <Link
                  to={`/papers/${paper.id}`}
                  className={`type-title hover:underline ${item.finished_at ? "text-soft line-through" : ""}`}
                >
                  {titleOf(paper)}
                </Link>
                <p className="type-mono text-soft">
                  {item.finished_at
                    ? `Completed · ${relativeDay(item.finished_at)}`
                    : `${shortAuthors(paper.authors)} · ${paper.page_count ?? "?"} pp.`}
                </p>
                <button
                  type="button"
                  className={textLink}
                  onClick={() => { change.mutate({ id: paper.id, finished: !item.finished_at }); }}
                >
                  {item.finished_at ? "Mark unread" : "Mark as read"}
                </button>
              </div>
            </li>
          );
        })}
      </ul>
      <Button
        className="mt-3 w-full type-label-sm"
        disabled={selected.length < 2 || selected.length > 8}
        onClick={() => void navigate(`/compare?papers=${selected.join(",")}`)}
      >
        Compare selected papers
      </Button>
    </Card>
  );
}

function Upload() {
  const input = useRef<HTMLInputElement>(null);
  const client = useQueryClient();
  const upload = useMutation({
    mutationFn: (files: File[]) =>
      unwrap(
        api.POST("/documents", {
          body: { files: files as unknown as string[] },
          bodySerializer: () => {
            const form = new FormData();
            for (const file of files) form.append("files", file);
            return form;
          },
        }),
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: papersQuery.queryKey }),
  });
  return (
    <div className="max-w-80">
      <input
        ref={input}
        type="file"
        accept="application/pdf,.pdf"
        multiple
        hidden
        data-testid="upload"
        onChange={(event) => {
          const files = [...(event.target.files ?? [])];
          event.target.value = "";
          if (files.length) upload.mutate(files);
        }}
      />
      <div className="text-right">
        <Button look="primary" icon="upload_file" disabled={upload.isPending} onClick={() => input.current?.click()}>
          {upload.isPending ? "Uploading…" : "Upload PDF"}
        </Button>
      </div>
      <div aria-live="polite" className="mt-2 type-small">
        <Problem error={upload.error} />
        {upload.data?.map((result) => (
          <p key={result.filename} className={result.error_code ? "text-error" : "text-soft"}>
            {result.filename}:{" "}
            {result.error_code
              ? explain(result.error_code)
              : result.is_new
                ? "added, now being processed."
                : "already in your library."}
          </p>
        ))}
      </div>
    </div>
  );
}
