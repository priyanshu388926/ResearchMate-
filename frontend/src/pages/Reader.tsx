import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { notesQuery, paperQuery, papersQuery, readingsQuery } from "../api/queries";
import { PdfPage, usePdf } from "../components/PdfPage";
import { Button, Card, Dialog, field, Problem, textLink } from "../components/ui";
import { plural, titleOf } from "../lib/format";

export function Reader() {
  const { id = "" } = useParams();
  const [params, setParams] = useSearchParams();
  const client = useQueryClient();
  const { data: paper, error } = useQuery(paperQuery(id));
  const { data: allNotes = [] } = useQuery(notesQuery);
  const { pdf, error: pdfError } = usePdf(`/api/documents/${id}/file`);
  const total = pdf?.numPages ?? 1;
  const page = Math.min(total, Math.max(1, Number(params.get("page")) || 1));
  const [isSharing, setIsSharing] = useState(false);
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(720);

  useEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.min(860, Math.floor(entry.contentRect.width)));
    });
    observer.observe(frame.current);
    return () => { observer.disconnect(); };
  }, []);

  const { mutate: record } = useMutation({
    mutationFn: (current: number) =>
      unwrap(
        api.PATCH("/readings/{document_id}", {
          params: { path: { document_id: id } },
          body: { page: current },
        }),
      ),
    onSuccess: () => client.invalidateQueries({ queryKey: readingsQuery.queryKey }),
  });
  useEffect(() => {
    if (!pdf) return;
    // Pages that are only flicked past do not count as read.
    const timer = setTimeout(() => { record(page); }, 1500);
    return () => { clearTimeout(timer); };
  }, [pdf, page, record]);

  const go = (next: number) => { setParams({ page: String(next) }); };
  const notes = allNotes.filter((note) => note.document_id === id);

  return (
    <div className="grid md:h-full lg:grid-cols-[minmax(0,1fr)_320px]">
      <section aria-label="Paper" className="min-h-0 overflow-y-auto px-6 py-5">
        <div className="sticky top-0 z-10 mx-auto mb-4 flex max-w-[860px] items-center justify-between gap-3 rounded-sm border border-line bg-paper px-3 py-1.5">
          <Button look="quiet" icon="chevron_left" aria-label="Previous page" disabled={page <= 1} onClick={() => { go(page - 1); }} />
          <label className="type-mono">
            Page{" "}
            <input
              key={page}
              type="number"
              min={1}
              max={total}
              defaultValue={page}
              onChange={(event) => {
                const next = event.target.valueAsNumber;
                if (next >= 1 && next <= total) go(next);
              }}
              className="w-14 rounded-xs border border-line px-1 text-center"
            />{" "}
            of {total}
          </label>
          <Button look="quiet" icon="chevron_right" aria-label="Next page" disabled={page >= total} onClick={() => { go(page + 1); }} />
        </div>
        <Problem error={error ?? pdfError} />
        <div ref={frame}>
          {pdf && <PdfPage pdf={pdf} number={page} width={width} quote={params.get("quote") ?? ""} />}
        </div>
      </section>

      <aside aria-label="Paper details" className="overflow-y-auto border-l border-line px-5 py-6">
        <p className="type-mono text-clay">{[paper?.year, paper?.topic].filter(Boolean).join(" · ")}</p>
        <h1 className="mt-1 type-headline-sm">{paper && titleOf(paper)}</h1>
        <p className="mt-1 type-small text-soft">{paper?.authors.join(", ")}</p>
        <div className="mt-4 flex flex-wrap gap-2">
          <Link to="/room" state={{ papers: [id] }} className={textLink}>Open in Room</Link>
          <Link to={`/compare?papers=${id}`} className={textLink}>Compare</Link>
          <a href={`/api/documents/${id}/file`} target="_blank" rel="noreferrer" className={textLink}>Open PDF</a>
          {paper?.is_owner && (
            <button type="button" className={textLink} onClick={() => { setIsSharing(true); }}>
              Details and sharing
            </button>
          )}
        </div>
        {paper && paper.outline.length > 0 && (
          <nav aria-label="Outline" className="mt-6 max-h-72 overflow-y-auto border-t border-line pt-4">
            <h2 className="mb-2 type-label-sm text-soft">Outline</h2>
            {paper.outline.map((entry, index) => (
              <button
                key={index}
                type="button"
                onClick={() => { go(entry.page); }}
                style={{ paddingLeft: 8 + (entry.path.length - 1) * 12 }}
                className="block w-full truncate rounded-xs py-1 pr-2 text-left type-small text-soft hover:bg-paper hover:text-ink"
              >
                {entry.path.at(-1)}
              </button>
            ))}
          </nav>
        )}
        <NoteForm key={page} documentId={id} page={page} />
        <h2 className="mt-6 mb-3 type-label-sm text-soft">{plural(notes.length, "note")}</h2>
        <div className="flex flex-col gap-3">
          {notes.map((note) => (
            <NoteCard key={note.id} note={note} onOpen={() => { setParams({ page: String(note.page), ...(note.quote && { quote: note.quote }) }); }} />
          ))}
        </div>
      </aside>
      {isSharing && paper && <Details paper={paper} onClose={() => { setIsSharing(false); }} />}
    </div>
  );
}

function NoteForm({ documentId, page }: { documentId: string; page: number }) {
  const client = useQueryClient();
  const [text, setText] = useState("");
  const [title, setTitle] = useState("");
  const [quote, setQuote] = useState("");
  const save = useMutation({
    mutationFn: () =>
      unwrap(api.POST("/notes", { body: { document_id: documentId, page, title, text: text || quote, quote } })),
    onSuccess: async () => {
      setText("");
      setTitle("");
      setQuote("");
      await client.invalidateQueries({ queryKey: notesQuery.queryKey });
    },
  });
  return (
    <form
      className="mt-6 flex flex-col gap-2 border-t border-line pt-4"
      onSubmit={(event) => {
        event.preventDefault();
        save.mutate();
      }}
    >
      <h2 className="type-label-sm text-soft">New note on page {page}</h2>
      <input aria-label="Note title" placeholder="Title" required maxLength={300} value={title} onChange={(e) => { setTitle(e.target.value); }} className={field} />
      {quote && <blockquote className="line-clamp-4 border-l-2 border-terracotta pl-3 type-quote">{quote}</blockquote>}
      <textarea aria-label="Note text" placeholder="What does this page show?" required={!quote} rows={3} maxLength={10000} value={text} onChange={(e) => { setText(e.target.value); }} className={field} />
      <Problem error={save.error} />
      <div className="flex gap-2">
        <Button look="primary" type="submit" className="type-label-sm" disabled={save.isPending}>Save note</Button>
        <Button
          className="type-label-sm"
          // Keeps the selection, which a click would otherwise clear.
          onMouseDown={(event) => { event.preventDefault(); }}
          onClick={() => { setQuote((window.getSelection()?.toString() ?? "").replace(/\s+/g, " ").trim().slice(0, 5000)); }}
        >
          Quote selection
        </Button>
      </div>
    </form>
  );
}

function NoteCard({ note, onOpen }: { note: Schemas["NoteView"]; onOpen: () => void }) {
  const client = useQueryClient();
  const remove = useMutation({
    mutationFn: () => unwrap(api.DELETE("/notes/{note_id}", { params: { path: { note_id: note.id } } })),
    onSuccess: () => client.invalidateQueries({ queryKey: notesQuery.queryKey }),
  });
  return (
    <Card className="p-4">
      <h3 className="type-title">{note.title}</h3>
      <p className="mt-1 line-clamp-6 type-quote">{note.text}</p>
      <p className="mt-2 flex justify-between type-mono">
        <button type="button" className="text-clay hover:underline" onClick={onOpen}>p. {note.page}</button>
        <button type="button" className="text-soft hover:text-error" onClick={() => { remove.mutate(); }}>Delete</button>
      </p>
    </Card>
  );
}

function Details({ paper, onClose }: { paper: Schemas["DocumentView"]; onClose: () => void }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const path = { document_id: paper.id };
  const readers = useQuery({
    queryKey: ["readers", paper.id],
    queryFn: () => unwrap(api.GET("/documents/{document_id}/readers", { params: { path } })),
  });
  const refresh = () => client.invalidateQueries({ queryKey: papersQuery.queryKey });
  const save = useMutation({
    mutationFn: (form: FormData) => {
      const text = (name: string) => (form.get(name) as string).trim() || null;
      return unwrap(
        api.PATCH("/documents/{document_id}", {
          params: { path },
          body: {
            title: text("title"),
            authors: (text("authors") ?? "").split(",").map((a) => a.trim()).filter(Boolean),
            year: Number(text("year")) || null,
            topic: text("topic"),
          },
        }),
      );
    },
    onSuccess: refresh,
  });
  const share = useMutation({
    mutationFn: (email: string) =>
      unwrap(api.POST("/documents/{document_id}/readers", { params: { path }, body: { email } })),
    onSuccess: () => readers.refetch(),
  });
  const unshare = useMutation({
    mutationFn: (email: string) =>
      unwrap(api.DELETE("/documents/{document_id}/readers/{email}", { params: { path: { ...path, email } } })),
    onSuccess: () => readers.refetch(),
  });
  const [isSure, setIsSure] = useState(false);
  const remove = useMutation({
    mutationFn: () => unwrap(api.DELETE("/documents/{document_id}", { params: { path } })),
    onSuccess: async () => {
      void navigate("/papers");
      await refresh();
    },
  });
  return (
    <Dialog title="Details and sharing" onClose={onClose}>
      <form
        className="grid grid-cols-2 gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          save.mutate(new FormData(event.currentTarget));
        }}
      >
        <label className="col-span-2 type-label">Title<input name="title" defaultValue={paper.title ?? ""} maxLength={500} className={field} /></label>
        <label className="col-span-2 type-label">Authors, separated by commas<input name="authors" defaultValue={paper.authors.join(", ")} className={field} /></label>
        <label className="type-label">Year<input name="year" type="number" min={1500} max={2200} defaultValue={paper.year ?? ""} className={field} /></label>
        <label className="type-label">Topic<input name="topic" defaultValue={paper.topic ?? ""} maxLength={80} className={field} /></label>
        <Button type="submit" look="primary" disabled={save.isPending}>{save.isSuccess ? "Saved" : "Save details"}</Button>
      </form>
      <h3 className="mt-6 mb-2 type-label">Readers</h3>
      {paper.visibility === "public" && <p className="type-small text-soft">Everyone with an account can read this paper.</p>}
      <ul>
        {readers.data?.map((email) => (
          <li key={email} className="flex justify-between py-1 type-small">
            {email}
            <button type="button" className={textLink} onClick={() => { unshare.mutate(email); }}>Remove</button>
          </li>
        ))}
      </ul>
      <form
        className="mt-2 flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          share.mutate(new FormData(event.currentTarget).get("email") as string);
        }}
      >
        <input name="email" type="email" required aria-label="Reader's email" placeholder="Email of another account" className={field} />
        <Button type="submit" icon="share" disabled={share.isPending}>Share</Button>
      </form>
      <div className="mt-3">
        <Problem error={save.error ?? share.error ?? unshare.error ?? remove.error} />
      </div>
      <div className="mt-6 border-t border-line pt-4">
        <Button
          icon="delete"
          className="text-error"
          disabled={remove.isPending}
          onClick={() => {
            if (isSure) remove.mutate();
            else setIsSure(true);
          }}
        >
          {isSure ? "Delete the paper and its notes" : "Delete paper"}
        </Button>
      </div>
    </Dialog>
  );
}
