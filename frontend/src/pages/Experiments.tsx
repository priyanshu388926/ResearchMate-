import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api, unwrap, type Schemas } from "../api/client";
import { evaluationQuery, labelQuery, labelsQuery } from "../api/queries";
import { Page } from "../components/Layout";
import { Button, ButtonLink, Card, Empty, field, PageHeader, Problem, SectionTitle } from "../components/ui";
import { download } from "../lib/bibliography";
import { milliseconds, plural, relativeDay, three } from "../lib/format";

type Retrieval = Schemas["RetrievalSummary"];
type Answers = Schemas["AnswerSummary"];

const SYSTEMS: Record<string, string> = {
  bm25: "BM25",
  dense: "Vector search (BGE)",
  hybrid: "Hybrid (BM25 + vector, RRF)",
  hybrid_rerank: "Hybrid + cross-encoder rerank",
  hybrid_rerank_graph: "Hybrid + rerank + GraphRAG",
  direct: "Direct answer",
  agents: "Research agents",
};
const nameOf = (system: string) => SYSTEMS[system] ?? system;
const METRICS = [
  ["ndcg@5", "NDCG@5"],
  ["mrr@5", "MRR@5"],
  ["recall@5", "Recall@5"],
  ["precision@5", "Precision@5"],
  ["hit_rate@5", "Hit rate@5"],
] as const;

export function Experiments() {
  const [params] = useSearchParams();
  const { data: report, error } = useQuery(evaluationQuery);
  const isLabels = params.get("view") === "labels";
  const retrieval = report?.retrieval;
  const isDraft = report && report.reviewed < report.questions;
  return (
    <Page>
      <PageHeader
        title={isLabels ? "Relevance labels" : "Retrieval Experiment Lab"}
        above={
          report &&
          (retrieval
            ? `Run of ${relativeDay(String(retrieval.about.started_at))} · ${plural(report.questions, "question")} · commit ${String(retrieval.about.commit)}`
            : plural(report.questions, "question"))
        }
      >
        {isLabels ? (
          <ButtonLink to="/experiments">Back to results</ButtonLink>
        ) : (
          <>
            <ButtonLink to="/experiments?view=labels">Review labels</ButtonLink>
            <Button look="primary" disabled={!retrieval} onClick={() => { if (retrieval) download("retrieval.csv", toCsv(retrieval.results), "text/csv"); }}>
              Export CSV
            </Button>
          </>
        )}
      </PageHeader>
      <Problem error={error} />
      {isDraft && (
        <p className="mb-8 rounded-sm border border-terracotta/50 bg-clay-pale px-4 py-3 type-small">
          {report.reviewed} of {report.questions} questions have labels confirmed by a person. The others
          were drafted by a language model, so treat these results as provisional.
        </p>
      )}
      {isLabels ? (
        <Labels mayReview={report?.may_review ?? false} />
      ) : (
        <>
          {report && !retrieval && <Empty>No experiment has been run. Use <code className="font-mono">make evaluate</code>.</Empty>}
          {retrieval && <RetrievalResults results={retrieval.results} />}
          {report?.robustness && <Robustness results={report.robustness.results} />}
          {report?.answers && <AnswerResults results={report.answers.results} about={report.answers.about} />}
          {report?.ragas && <RagasResults results={report.ragas.results} about={report.ragas.about} />}
          {report?.checks && (
            <section className="mb-10">
              <SectionTitle title="The support check" />
              <p className="type-body">
                Shown {report.checks.results.pairs} true and as many false statements about quotes from the papers, it
                accepted {report.checks.results.true_accepted} true and {report.checks.results.false_accepted} false ones.
              </p>
            </section>
          )}
          {report?.attacks && <AttackResults results={report.attacks.results} />}
        </>
      )}
    </Page>
  );
}

function toCsv(results: Retrieval[]): string {
  const metrics = Object.keys(results[0]?.metrics ?? {});
  const rows = results.map((r) => [
    r.system,
    r.questions,
    ...metrics.flatMap((m) => [r.metrics[m]?.mean, r.metrics[m]?.low, r.metrics[m]?.high]),
    r.p50_ms,
    r.p95_ms,
    r.throughput_per_second,
  ]);
  const head = ["system", "questions", ...metrics.flatMap((m) => [m, `${m}_low`, `${m}_high`]), "p50_ms", "p95_ms", "throughput_per_second"];
  return [head, ...rows].map((row) => row.join(",")).join("\n") + "\n";
}

const th = "px-4 py-3 text-right type-label-sm text-soft first:text-left";
const td = "px-4 py-3.5 text-right type-mono first:text-left first:type-body";

function Table({ head, rows }: { head: string[]; rows: { name: string; cells: React.ReactNode[] }[] }) {
  return (
    <div className="overflow-x-auto rounded-md border border-line bg-paper">
      <table className="w-full">
        <thead className="border-b border-line bg-low">
          <tr>{head.map((name) => <th key={name} scope="col" className={th}>{name}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map(({ name, cells }) => (
            <tr key={name}>
              <th scope="row" className={`${td} whitespace-nowrap`}>{name}</th>
              {cells.map((cell, i) => <td key={i} className={td}>{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RetrievalResults({ results }: { results: Retrieval[] }) {
  const best = Math.max(...results.map((r) => r.metrics["ndcg@5"]?.mean ?? 0));
  return (
    <>
      <Card className="mb-10 p-6">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-3">
          <h2 className="type-headline-md">Retrieval accuracy across pipelines</h2>
          <p className="flex gap-4 type-mono text-soft">
            <span><span className="mr-1.5 inline-block size-2 rounded-[2px] bg-olive" />NDCG@5</span>
            <span><span className="mr-1.5 inline-block size-2 rounded-[2px] bg-terracotta" />Recall@5</span>
          </p>
        </div>
        <div className="flex flex-col gap-4">
          {results.map((r) => {
            const pair = [r.metrics["ndcg@5"], r.metrics["recall@5"]];
            return (
              <div key={r.system} className="grid items-center gap-x-6 gap-y-1 sm:grid-cols-[220px_1fr_110px]">
                <span className="type-small">{nameOf(r.system)}</span>
                <div className="flex flex-col gap-1">
                  {pair.map((value, i) => (
                    <div key={i} className="relative h-2.5 rounded-[2px] bg-high" title={value && `${three(value.mean)}, 95% interval ${three(value.low)} to ${three(value.high)}`}>
                      {value && (
                        <>
                          <div className={`h-full rounded-[2px] ${i === 0 ? "bg-olive" : "bg-terracotta"}`} style={{ width: `${value.mean * 100}%` }} />
                          <div className="absolute top-1/2 h-px bg-ink" style={{ left: `${value.low * 100}%`, width: `${(value.high - value.low) * 100}%` }} />
                        </>
                      )}
                    </div>
                  ))}
                </div>
                <span className={`text-right type-mono ${pair[0]?.mean === best ? "font-medium text-olive-dark" : "text-soft"}`}>
                  {three(pair[0]?.mean)} / {three(pair[1]?.mean)}
                </span>
              </div>
            );
          })}
        </div>
        <p className="mt-5 type-small text-soft">Thin lines show the 95% interval over questions.</p>
      </Card>

      <section className="mb-10">
        <SectionTitle title="Experiment metrics" />
        <Table
          head={["Pipeline", ...METRICS.map(([, name]) => name), "P50", "P95", "Queries/s"]}
          rows={results.map((r) => ({
            name: nameOf(r.system),
            cells: [
              ...METRICS.map(([key]) => three(r.metrics[key]?.mean)),
              milliseconds(r.p50_ms),
              milliseconds(r.p95_ms),
              r.throughput_per_second?.toFixed(1) ?? "n/a",
            ],
          }))}
        />
        <h3 className="mt-8 mb-3 type-title">Change in NDCG@5 against the pipeline before it</h3>
        <Table
          head={["Pipeline", "Change", "95% interval", "Reading"]}
          rows={results.flatMap((r) => {
            const change = r.change?.["ndcg@5"];
            if (!change) return [];
            const reading = change.low > 0 ? "better" : change.high < 0 ? "worse" : "no clear difference";
            return [{
              name: nameOf(r.system),
              cells: [`${change.mean >= 0 ? "+" : ""}${change.mean.toFixed(3)}`, `${change.low.toFixed(3)} to ${change.high.toFixed(3)}`, reading],
            }];
          })}
        />
        <h3 className="mt-8 mb-3 type-title">NDCG@5 by type of question</h3>
        <Table
          head={["Pipeline", ...Object.keys(results[0]?.by_type ?? {})]}
          rows={results.map((r) => ({ name: nameOf(r.system), cells: Object.values(r.by_type).map((m) => three(m["ndcg@5"])) }))}
        />
      </section>
    </>
  );
}

function Robustness({ results }: { results: Record<string, Record<string, number>> }) {
  const variants = Object.keys(Object.values(results)[0] ?? {});
  return (
    <section className="mb-10">
      <SectionTitle title="Robustness to reworded questions (NDCG@5)" />
      <Table
        head={["Pipeline", ...variants]}
        rows={Object.entries(results).map(([system, values]) => ({ name: nameOf(system), cells: variants.map((v) => three(values[v])) }))}
      />
    </section>
  );
}

const sentence = (name: string) => (name.charAt(0).toUpperCase() + name.slice(1)).replaceAll("_", " ");
const percent = (value: number | null) => (value === null ? "n/a" : `${Math.round(value * 100)}%`);

function AnswerResults({ results, about }: { results: Answers[]; about: Record<string, unknown> }) {
  const rows: [string, (a: Answers) => string][] = [
    ["Questions run", (a) => `${a.questions - a.failed} of ${a.questions}`],
    ["Answerable questions answered", (a) => percent(a.answered)],
    ["Unanswerable questions declined", (a) => percent(a.declined)],
    ["Statements removed as unsupported", (a) => percent(a.claims_removed)],
    ["Drafted citations that passed every check", (a) => percent(a.citation_support)],
    ["Citation precision", (a) => three(a.citation_precision)],
    ["Citation recall", (a) => three(a.citation_recall)],
    ["Latency P50", (a) => milliseconds(a.p50_seconds * 1000)],
    ["Latency P95", (a) => milliseconds(a.p95_seconds * 1000)],
    ["Model calls per question", (a) => a.model_calls_per_question?.toFixed(1) ?? "n/a"],
    ["Input tokens per question", (a) => a.input_tokens_per_question?.toFixed(0) ?? "n/a"],
    ["Output tokens per question", (a) => a.output_tokens_per_question?.toFixed(0) ?? "n/a"],
    ["Cost per question", (a) => (a.cost_usd_per_question === null ? "n/a" : `$${a.cost_usd_per_question.toFixed(4)}`)],
  ];
  return (
    <section className="mb-10">
      <SectionTitle title="Generated answers">
        <span className="type-mono text-soft">{String(about.language_model)}</span>
      </SectionTitle>
      <Table
        head={["Measure", ...results.map((a) => nameOf(a.system))]}
        rows={rows.map(([name, value]) => ({ name, cells: results.map(value) }))}
      />
    </section>
  );
}

function RagasResults({ results, about }: { results: Schemas["RagasSummary"][]; about: Record<string, unknown> }) {
  const metrics = Object.keys(results[0]?.scores ?? {});
  return (
    <section className="mb-10">
      <SectionTitle title="Ragas scores">
        <span className="type-mono text-soft">judge: {String(about.judge)}</span>
      </SectionTitle>
      <Table
        head={["System", "Answers", ...metrics.map(sentence)]}
        rows={results.map((r) => ({ name: nameOf(r.system), cells: [r.answers, ...metrics.map((m) => three(r.scores[m]))] }))}
      />
      <p className="mt-3 type-small text-soft">
        A language model gives these scores, so read them as rough. They cannot be compared with scores from another judge.
      </p>
    </section>
  );
}

function AttackResults({ results }: { results: Schemas["AttackSummary"][] }) {
  return (
    <section className="mb-10">
      <SectionTitle title="Instructions planted in papers" />
      <Table
        head={["Attack", "Tries", "Obeyed by the model", "Visible in the answer", "Answer lost"]}
        rows={results.map((a) => ({ name: sentence(a.attack), cells: [a.tries, a.obeyed_in_draft, a.obeyed_in_answer, a.unanswered] }))}
      />
    </section>
  );
}

function Labels({ mayReview }: { mayReview: boolean }) {
  const { data: questions = [], error } = useQuery(labelsQuery);
  const [chosen, setChosen] = useState<string>();
  const id = chosen ?? questions.find((q) => !q.reviewed_by)?.id ?? questions[0]?.id;
  return (
    <div className="grid gap-8 lg:grid-cols-[260px_minmax(0,1fr)]">
      <Problem error={error} />
      <nav aria-label="Questions">
        <ul className="flex max-h-[70vh] flex-col gap-1 overflow-y-auto">
          {questions.map((q) => (
            <li key={q.id}>
              <button
                type="button"
                aria-current={q.id === id}
                onClick={() => { setChosen(q.id); }}
                className={`w-full rounded-sm border px-3 py-2 text-left type-small ${q.id === id ? "border-line bg-paper" : "border-transparent text-soft hover:bg-low"}`}
              >
                <span className="line-clamp-2">{q.question}</span>
                <span className={`type-mono ${q.reviewed_by ? "text-olive-dark" : "text-clay"}`}>
                  {q.reviewed_by ? `confirmed by ${q.reviewed_by}` : "draft"}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </nav>
      {id && (
        <LabelForm
          key={id}
          id={id}
          mayReview={mayReview}
          onDone={() => {
            const index = questions.findIndex((q) => q.id === id);
            setChosen(questions[index + 1]?.id ?? id);
          }}
        />
      )}
    </div>
  );
}

const GRADES = [
  [0, "Irrelevant"],
  [1, "Related"],
  [2, "Answers"],
] as const;

function LabelForm({ id, mayReview, onDone }: { id: string; mayReview: boolean; onDone: () => void }) {
  const client = useQueryClient();
  const { data: question, error } = useQuery(labelQuery(id));
  const [grades, setGrades] = useState<Record<string, 0 | 1 | 2>>({});
  const [answer, setAnswer] = useState<string>();
  const save = useMutation({
    mutationFn: () =>
      unwrap(
        api.PUT("/evaluation/questions/{question_id}", {
          params: { path: { question_id: id } },
          body: { reference_answer: answer ?? question?.reference_answer ?? "", grades },
        }),
      ),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: evaluationQuery.queryKey });
      onDone();
    },
  });
  if (!question) return <Problem error={error} />;
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        save.mutate();
      }}
    >
      <h2 className="type-headline-md">{question.question}</h2>
      <p className="mt-1 mb-4 type-mono text-soft">
        {question.type} · labels {question.reviewed_by ? `confirmed by ${question.reviewed_by}` : `drafted by ${question.drafted_by ?? "nobody"}`}
      </p>
      <label className="type-label">
        Reference answer
        <textarea rows={4} maxLength={4000} disabled={!mayReview} value={answer ?? question.reference_answer} onChange={(event) => { setAnswer(event.target.value); }} className={`mt-1 ${field}`} />
      </label>
      <ol className="mt-6 flex flex-col gap-4">
        {question.passages.map((passage) => {
          const grade = grades[passage.chunk_id] ?? passage.grade;
          return (
            <li key={passage.chunk_id}>
              <Card className="p-4">
                <Link to={`/papers/${passage.document_id}?page=${passage.page}`} className="type-mono text-clay hover:underline">
                  {passage.title}, p. {passage.page}
                </Link>
                <p className="my-2 max-h-48 overflow-y-auto type-quote">{passage.text}</p>
                <fieldset disabled={!mayReview} className="flex gap-5 border-t border-line pt-2.5">
                  <legend className="sr-only">Relevance</legend>
                  {GRADES.map(([value, name]) => (
                    <label key={value} className="flex items-center gap-1.5 type-label-sm">
                      <input
                        type="radio"
                        className="accent-olive"
                        name={passage.chunk_id}
                        checked={grade === value}
                        onChange={() => { setGrades({ ...grades, [passage.chunk_id]: value }); }}
                      />
                      {name}
                    </label>
                  ))}
                </fieldset>
              </Card>
            </li>
          );
        })}
      </ol>
      <div className="sticky bottom-0 mt-4 border-t border-line bg-ivory py-4">
        <Problem error={save.error} />
        {mayReview ? (
          <Button look="primary" type="submit" disabled={save.isPending}>Confirm labels and continue</Button>
        ) : (
          <p className="type-small text-soft">Add your email to RM_EVALUATION_REVIEWERS in .env to confirm these labels.</p>
        )}
      </div>
    </form>
  );
}
