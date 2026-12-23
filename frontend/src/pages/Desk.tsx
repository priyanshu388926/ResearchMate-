import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api, unwrap } from "../api/client";
import {
  activityQuery,
  collectionsQuery,
  conversationsQuery,
  meQuery,
  notesQuery,
  papersQuery,
  readingsQuery,
} from "../api/queries";
import { Icon } from "../components/Icon";
import { Page } from "../components/Layout";
import { PaperPicker } from "../components/PaperPicker";
import { Button, Card, Dialog, Empty, field, Meter, Problem, SectionTitle, textLink } from "../components/ui";
import { useAsk } from "../lib/ask";
import { authorYear, clock, plural, relativeDay, shortAuthors, titleOf } from "../lib/format";

const STAGES = ["parsing", "chunking", "embedding", "indexing"];

function greeting(hour: number) {
  return hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
}

export function Desk() {
  const ask = useAsk();
  const { data: me } = useQuery(meQuery);
  const { data: library } = useQuery(papersQuery);
  const { data: readings = [] } = useQuery(readingsQuery);
  const { data: notes = [] } = useQuery(notesQuery);
  const { data: conversations = [] } = useQuery(conversationsQuery);
  const { data: collections = [] } = useQuery(collectionsQuery);
  const { data: activity = [] } = useQuery(activityQuery);
  const [adding, setAdding] = useState(false);
  const now = new Date();
  const papers = library?.items ?? [];
  const byId = new Map(papers.map((paper) => [paper.id, paper]));
  const waiting = papers.filter((p) => p.status === "pending" || p.status === "processing");
  const opened = readings
    .filter((r) => r.opened_at && byId.has(r.document_id))
    .sort((a, b) => (b.opened_at ?? "").localeCompare(a.opened_at ?? ""))
    .slice(0, 3);
  const recent = opened.length
    ? opened.map((r) => ({ id: r.document_id, when: r.opened_at }))
    : papers.slice(0, 3).map((p) => ({ id: p.id, when: p.created_at }));

  return (
    <Page>
      <header className="flex flex-wrap items-start justify-between gap-6">
        <div>
          <p className="type-mono text-soft">
            {now.toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "short", year: "numeric" })}
          </p>
          <h1 className="mt-1 type-display">
            {greeting(now.getHours())}, {me?.display_name}.
          </h1>
          <p className="mt-1 text-soft">
            {library && plural(papers.length - waiting.length, "paper")} ready to search,{" "}
            {plural(conversations.length, "research session")} so far.
          </p>
        </div>
        <Card className="w-full p-4 sm:w-64">
          <div className="flex justify-between">
            <h2 className="type-label-sm">Corpus indexing</h2>
            <span className="type-mono text-clay">{waiting.length} active</span>
          </div>
          {waiting.length === 0 && <p className="mt-2 type-small text-soft">Every paper is indexed.</p>}
          {waiting.slice(0, 3).map((paper) => {
            const stage = paper.job?.stage ?? "waiting";
            return (
              <div key={paper.id} className="mt-2.5">
                <p className="mb-1.5 flex justify-between gap-2 type-small">
                  <span className="truncate">{titleOf(paper)}</span>
                  <span className="text-soft">{stage}</span>
                </p>
                <Meter
                  tone="terracotta"
                  label={`Progress of ${titleOf(paper)}`}
                  value={(STAGES.indexOf(stage) + 1) / (STAGES.length + 1)}
                />
              </div>
            );
          })}
        </Card>
      </header>

      <form
        className="mt-6 flex items-center gap-3 rounded-md border border-line bg-paper py-2 pr-2 pl-4"
        onSubmit={(event) => {
          event.preventDefault();
          const question = new FormData(event.currentTarget).get("question") as string;
          if (question.trim()) ask.mutate({ question });
        }}
      >
        <Icon name="search" className="text-soft" />
        <input
          name="question"
          aria-label="Research question"
          maxLength={2000}
          placeholder={`Ask a research question across ${plural(papers.length, "paper")}…`}
          className="min-w-0 flex-1 bg-transparent outline-none placeholder:text-soft"
        />
        <Button look="primary" type="submit" className="type-label-sm" disabled={ask.isPending}>
          Open in Room
        </Button>
      </form>
      <Problem error={ask.error} />
      {conversations.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="type-mono text-soft">Recent queries:</span>
          {conversations.slice(0, 3).map((conversation) => (
            <Link
              key={conversation.id}
              to={`/room/${conversation.id}`}
              className="max-w-xs truncate rounded-xs border border-line bg-paper px-2.5 py-1 type-small hover:bg-low"
            >
              {conversation.title}
            </Link>
          ))}
        </div>
      )}

      <section className="mt-10">
        <SectionTitle title={opened.length ? "Recently opened papers" : "Recently added papers"}>
          <Link to="/papers" className={textLink}>
            View all {plural(papers.length, "paper")}
          </Link>
        </SectionTitle>
        {library && papers.length === 0 && (
          <Empty>
            Your library is empty. <Link to="/papers" className="underline">Upload your first PDF</Link>.
          </Empty>
        )}
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {recent.map(({ id, when }) => {
            const paper = byId.get(id);
            if (!paper) return null;
            const count = notes.filter((note) => note.document_id === id).length;
            return (
              <Card key={id} className="flex flex-col">
                <p className="type-mono text-clay">{[paper.year, paper.topic].filter(Boolean).join(" · ")}</p>
                <h3 className="mt-1.5 type-headline-sm">
                  <Link to={`/papers/${id}`} className="line-clamp-3 hover:underline">
                    {titleOf(paper)}
                  </Link>
                </h3>
                <p className="mt-1 mb-4 type-small text-soft">{shortAuthors(paper.authors)}</p>
                <p className="mt-auto flex justify-between border-t border-line pt-3 type-mono text-soft">
                  <span>{when && relativeDay(when)}</span>
                  <span>{plural(count, "note")}</span>
                </p>
              </Card>
            );
          })}
        </div>
      </section>

      <section className="mt-10">
        <SectionTitle title="Current research collections">
          <button type="button" className={textLink} onClick={() => { setAdding(true); }}>
            New collection
          </button>
        </SectionTitle>
        {collections.length === 0 && <Empty>Group papers that belong to one question into a collection.</Empty>}
        <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {collections.map((collection) => (
            <Card key={collection.id} className="flex flex-col">
              <h3 className="type-headline-sm">
                <Link to={`/papers?collection=${collection.id}`} className="hover:underline">
                  {collection.name}
                </Link>
              </h3>
              <p className="mt-1 mb-4 type-small text-soft">{collection.description}</p>
              <p className="mt-auto flex justify-between border-t border-line pt-3 type-mono text-soft">
                <span>{plural(collection.document_ids.length, "paper")}</span>
                <Link to={`/map?collection=${collection.id}`} className="hover:underline">Open in map</Link>
              </p>
            </Card>
          ))}
        </div>
      </section>

      <div className="mt-10 grid gap-10 lg:grid-cols-[2fr_3fr]">
        <section>
          <SectionTitle title="Research activity" />
          {activity.length === 0 && <p className="text-soft">Nothing yet.</p>}
          <ol className="ml-1.5 border-l border-line">
            {activity.slice(0, 8).map((item, index) => (
              <li key={index} className="relative pb-5 pl-5">
                <span
                  className={`absolute top-1.5 -left-[4.5px] size-2 rounded-full ${item.kind === "question" ? "bg-olive" : "bg-terracotta"}`}
                />
                <p className="type-mono text-soft">
                  {relativeDay(item.at)}, {clock(item.at)}
                </p>
                <p>
                  {{ question: "Asked", upload: "Added", note: "Noted", review: "Drafted" }[item.kind]}: {item.text}
                </p>
              </li>
            ))}
          </ol>
        </section>
        <section>
          <SectionTitle title="Recent notes">
            <Link to="/reviews" className={textLink}>
              Open literature reviews
            </Link>
          </SectionTitle>
          {notes.length === 0 && <Empty>Save a passage from the Research Room or the reader as a note.</Empty>}
          <div className="flex flex-col gap-4">
            {notes.slice(0, 4).map((note) => {
              const paper = byId.get(note.document_id);
              return (
                <Card key={note.id}>
                  <div className="flex justify-between gap-4">
                    <h3 className="type-headline-sm">{note.title}</h3>
                    <Link
                      to={`/papers/${note.document_id}?page=${note.page}`}
                      className="shrink-0 type-mono text-clay hover:underline"
                    >
                      {paper && authorYear(paper)}, p. {note.page}
                    </Link>
                  </div>
                  <p className="mt-2 line-clamp-4 type-quote">{note.text}</p>
                </Card>
              );
            })}
          </div>
        </section>
      </div>
      {adding && <NewCollection papers={papers} onClose={() => { setAdding(false); }} />}
    </Page>
  );
}

function NewCollection({
  papers,
  onClose,
}: {
  papers: Parameters<typeof PaperPicker>[0]["papers"];
  onClose: () => void;
}) {
  const client = useQueryClient();
  const [selected, setSelected] = useState<string[]>([]);
  const save = useMutation({
    mutationFn: (form: FormData) =>
      unwrap(
        api.POST("/collections", {
          body: {
            name: form.get("name") as string,
            description: form.get("description") as string,
            document_ids: selected,
          },
        }),
      ),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: collectionsQuery.queryKey });
      onClose();
    },
  });
  return (
    <Dialog title="New collection" onClose={onClose}>
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault();
          save.mutate(new FormData(event.currentTarget));
        }}
      >
        <label className="type-label">
          Name
          <input name="name" required maxLength={120} className={`mt-1 ${field}`} />
        </label>
        <label className="type-label">
          Description
          <input name="description" maxLength={1000} className={`mt-1 ${field}`} />
        </label>
        <PaperPicker papers={papers} selected={selected} onChange={setSelected} />
        <Problem error={save.error} />
        <Button look="primary" type="submit" disabled={save.isPending}>
          Create collection
        </Button>
      </form>
    </Dialog>
  );
}
