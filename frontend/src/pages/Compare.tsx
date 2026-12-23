import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { factsQuery, usePapers } from "../api/queries";
import { PaperPicker } from "../components/PaperPicker";
import { Button, Dialog, Empty, PageHeader, Problem } from "../components/ui";
import { DIMENSIONS, factsFor, toMarkdownTable } from "../lib/comparison";
import { authorYear, plural, titleOf } from "../lib/format";

const MAX_PAPERS = 6;

export function Compare() {
  const [params, setParams] = useSearchParams();
  const ids = (params.get("papers") ?? "").split(",").filter(Boolean).slice(0, MAX_PAPERS);
  const papers = usePapers().filter((paper) => paper.status === "ready");
  const { data = [], error, isFetching } = useQuery(factsQuery(ids));
  const [picking, setPicking] = useState(false);
  const [copied, setCopied] = useState(false);
  const facts = ids.flatMap((id) => data.filter((paper) => paper.document_id === id));

  return (
    <div className="px-5 py-8 md:px-10">
      <PageHeader
        title="Comparison Matrix"
        above={plural(facts.length, "paper selected", "papers selected")}
        below="Each entry links to the sentence it was read from. Sentences written by the language model passed the citation checks, but nobody has reviewed them."
      >
        <Button onClick={() => { setPicking(true); }}>Select papers</Button>
        <Button
          look="primary"
          disabled={!facts.length}
          onClick={() => {
            void navigator.clipboard.writeText(toMarkdownTable(facts)).then(() => { setCopied(true); });
          }}
        >
          {copied ? "Copied" : "Copy Markdown table"}
        </Button>
      </PageHeader>
      <Problem error={error} />
      {ids.length === 0 && <Empty>Select two or more papers to compare them side by side.</Empty>}
      {facts.length > 0 && (
        <div className={`overflow-x-auto rounded-md border border-line bg-paper ${isFetching ? "opacity-60" : ""}`}>
          <table className="w-full border-collapse text-left align-top">
            <thead>
              <tr className="border-b border-line bg-low align-top">
                <th scope="col" className="w-36 p-4 type-label-sm text-soft">Dimension</th>
                {facts.map((paper) => (
                  <th key={paper.document_id} scope="col" className="min-w-56 border-l border-line p-4">
                    <Link to={`/papers/${paper.document_id}`} className="line-clamp-3 type-headline-sm hover:underline">
                      {titleOf(paper)}
                    </Link>
                    <span className="type-mono text-clay">{authorYear(paper)}</span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {DIMENSIONS.map(({ name, kinds, isList }) => (
                <tr key={name} className="border-b border-line align-top last:border-0">
                  <th scope="row" className="bg-low p-4 type-label-sm">{name}</th>
                  {facts.map((paper) => {
                    const found = factsFor(paper, kinds);
                    return (
                      <td key={paper.document_id} className="border-l border-line p-4 type-small">
                        {found.length === 0 && <span className="text-soft">Not found</span>}
                        <ul className={isList ? "flex flex-wrap gap-x-2 gap-y-1 type-mono" : "flex flex-col gap-2.5"}>
                          {found.map((fact) => (
                            <li key={`${fact.kind}:${fact.key}`}>
                              <Link
                                to={`/papers/${paper.document_id}?page=${fact.page_start}&quote=${encodeURIComponent(fact.quote)}`}
                                title={`“${fact.quote}” (p. ${fact.page_start})`}
                                className="hover:underline"
                              >
                                {fact.name}
                                {isList ? "" : <span className="ml-1 type-mono text-clay">p. {fact.page_start}</span>}
                              </Link>
                            </li>
                          ))}
                        </ul>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {picking && (
        <Selection
          papers={papers}
          initial={ids}
          onClose={() => { setPicking(false); }}
          onDone={(next) => {
            setPicking(false);
            setCopied(false);
            setParams(next.length ? { papers: next.join(",") } : {});
          }}
        />
      )}
    </div>
  );
}

function Selection({
  papers,
  initial,
  onClose,
  onDone,
}: {
  papers: ReturnType<typeof usePapers>;
  initial: string[];
  onClose: () => void;
  onDone: (ids: string[]) => void;
}) {
  const [selected, setSelected] = useState(initial);
  return (
    <Dialog title={`Select up to ${MAX_PAPERS} papers`} onClose={onClose}>
      <PaperPicker papers={papers} selected={selected} limit={MAX_PAPERS} onChange={setSelected} />
      <Button look="primary" className="mt-4 w-full" onClick={() => { onDone(selected); }}>
        Show comparison
      </Button>
    </Dialog>
  );
}
