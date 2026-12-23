import { useQuery } from "@tanstack/react-query";
import { useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import type { Schemas } from "../api/client";
import { collectionsQuery, factsQuery, graphQuery, papersQuery } from "../api/queries";
import { ButtonLink, Empty, field, Problem } from "../components/ui";
import { authorYear, plural } from "../lib/format";
import { labelOf, layOut, radius, readable, type Placed } from "../lib/layout";

type Kind = Schemas["EntityKind"];

const KINDS: { name: string; one: string; kinds: Kind[]; color: string }[] = [
  { name: "Papers", one: "Paper", kinds: ["paper"], color: "var(--color-olive)" },
  { name: "Methods", one: "Method", kinds: ["method", "model"], color: "var(--color-terracotta)" },
  { name: "Datasets", one: "Dataset", kinds: ["dataset"], color: "var(--color-high)" },
  { name: "Authors", one: "Author", kinds: ["author"], color: "var(--color-ink)" },
];
const groupOf = (kind: Kind) => KINDS.find((group) => group.kinds.includes(kind));

const RELATIONS: Partial<Record<Schemas["Relation"], string>> = {
  PAPER_HAS_AUTHOR: "author",
  PAPER_USES_METHOD: "uses",
  PAPER_USES_MODEL: "uses",
  PAPER_EVALUATES_ON_DATASET: "evaluates on",
  PAPER_CITES_PAPER: "cites",
};

export function KnowledgeMap() {
  const [params, setParams] = useSearchParams();
  const { data: library } = useQuery(papersQuery);
  const { data: collections = [] } = useQuery(collectionsQuery);
  const collection = collections.find((c) => c.id === params.get("collection"));
  const topic = params.get("topic") ?? undefined;
  const [hidden, setHidden] = useState<string[]>(["Authors"]);
  const [sharedOnly, setSharedOnly] = useState(true);
  const [chosen, setChosen] = useState<string | null>(null);
  const kinds = KINDS.filter((group) => !hidden.includes(group.name)).flatMap((group) => group.kinds);
  const { data: graph, error, isPending } = useQuery({
    ...graphQuery({
      topic,
      document_ids: collection?.document_ids,
      kinds: [...new Set<Kind>(["paper", ...kinds])],
      min_papers: sharedOnly ? 2 : 1,
    }),
    // Wait for the collection instead of briefly loading every paper.
    enabled: !params.has("collection") || Boolean(collection),
  });
  const placed = useMemo(() => (graph ? layOut(graph) : undefined), [graph]);
  const node = chosen ? placed?.byId.get(chosen) : undefined;

  return (
    <div className="flex min-h-[80vh] flex-col md:h-full">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-line px-6 py-5">
        <div>
          <h1 className="type-headline-md">Knowledge Map</h1>
          <p className="type-mono text-soft">
            {graph && `${plural(graph.nodes.length, "entity", "entities")} · ${plural(graph.edges.length, "relationship")}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <select
            aria-label="Papers shown"
            value={collection ? `collection=${collection.id}` : topic ? `topic=${topic}` : ""}
            onChange={(event) => {
              const [name, value] = event.target.value.split("=");
              setParams(name && value ? { [name]: value } : {});
              setChosen(null);
            }}
            className={`max-w-56 ${field}`}
          >
            <option value="">All papers</option>
            {library?.topics.map((name) => <option key={name} value={`topic=${name}`}>{name}</option>)}
            {collections.map((c) => <option key={c.id} value={`collection=${c.id}`}>{c.name}</option>)}
          </select>
          <label className="flex items-center gap-2 type-label-sm">
            <input type="checkbox" className="accent-olive" checked={sharedOnly} onChange={(event) => { setSharedOnly(event.target.checked); }} />
            Shared by several papers
          </label>
          <div className="flex gap-3" role="group" aria-label="Entity kinds">
            {KINDS.map((group) => {
              const isOn = !hidden.includes(group.name);
              return (
                <button
                  key={group.name}
                  type="button"
                  aria-pressed={isOn}
                  disabled={group.name === "Papers"}
                  onClick={() => { setHidden(isOn ? [...hidden, group.name] : hidden.filter((name) => name !== group.name)); }}
                  className={`flex items-center gap-1.5 type-label-sm ${isOn ? "" : "text-soft line-through"}`}
                >
                  <span className="size-2.5 rounded-full border border-outline/50" style={{ background: group.color }} />
                  {group.name}
                </button>
              );
            })}
          </div>
        </div>
      </header>
      <div className="grid min-h-0 flex-1 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="relative min-h-[420px] overflow-hidden bg-paper">
          <div className="absolute inset-x-6 top-6 z-10"><Problem error={error} /></div>
          {graph?.nodes.length === 0 && !isPending && (
            <div className="p-10"><Empty>No papers with extracted entities yet. They appear after a paper is processed.</Empty></div>
          )}
          {placed && placed.nodes.length > 0 && (
            <Canvas
              // Zoom and position start again when other papers are shown.
              key={params.toString()}
              placed={placed}
              edges={graph?.edges ?? []}
              chosen={chosen}
              onChoose={setChosen}
            />
          )}
        </div>
        <aside aria-label="Selected entity" className="flex min-h-0 flex-col overflow-y-auto border-l border-line px-6 py-6">
          {node && graph && placed ? (
            <Side node={node} edges={graph.edges} byId={placed.byId} onChoose={setChosen} />
          ) : (
            <p className="text-soft">Select an entity to see what it is connected to and the sentence behind each connection.</p>
          )}
        </aside>
      </div>
    </div>
  );
}

function Canvas({
  placed,
  edges,
  chosen,
  onChoose,
}: {
  placed: ReturnType<typeof layOut>;
  edges: Schemas["GraphEdge"][];
  chosen: string | null;
  onChoose: (id: string | null) => void;
}) {
  const { nodes, byId } = placed;
  const xs = nodes.map((n) => n.x);
  const ys = nodes.map((n) => n.y);
  const start = {
    x: Math.min(...xs) - 70,
    y: Math.min(...ys) - 40,
    w: Math.max(...xs) - Math.min(...xs) + 140,
    h: Math.max(...ys) - Math.min(...ys) + 90,
  };
  const [view, setView] = useState(start);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const near = new Set(
    chosen ? edges.flatMap((e) => (e.source === chosen || e.target === chosen ? [e.source, e.target] : [])) : [],
  );
  const fits = useMemo(() => readable(nodes), [nodes]);
  // Zoomed in, there is room for every name.
  const isNamed = (id: string) => fits.has(id) || id === chosen || near.has(id) || view.w < start.w / 2;
  const faded = (id: string) => chosen !== null && id !== chosen && !near.has(id);

  const zoom = (factor: number, cx = view.x + view.w / 2, cy = view.y + view.h / 2) => {
    setView((v) => {
      const w = Math.min(start.w * 2, Math.max(start.w / 12, v.w * factor));
      const f = w / v.w;
      return { x: cx - (cx - v.x) * f, y: cy - (cy - v.y) * f, w, h: v.h * f };
    });
  };
  const unitsPerPixel = () => 1 / (svg.current?.getScreenCTM()?.a ?? 1);

  return (
    <>
      <svg
        ref={svg}
        role="group"
        aria-label="Graph of papers and the entities they share"
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        className="absolute inset-0 size-full cursor-grab touch-none select-none"
        onWheel={(event) => {
          const matrix = svg.current?.getScreenCTM();
          if (!matrix) return;
          const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
          zoom(event.deltaY > 0 ? 1.12 : 0.89, point.x, point.y);
        }}
        onPointerDown={(event) => { drag.current = { x: event.clientX, y: event.clientY }; }}
        onPointerMove={(event) => {
          if (!drag.current) return;
          const unit = unitsPerPixel();
          const dx = (event.clientX - drag.current.x) * unit;
          const dy = (event.clientY - drag.current.y) * unit;
          drag.current = { x: event.clientX, y: event.clientY };
          setView((v) => ({ ...v, x: v.x - dx, y: v.y - dy }));
        }}
        onPointerUp={() => { drag.current = null; }}
        onPointerLeave={() => { drag.current = null; }}
      >
        {edges.map((edge) => {
          const a = byId.get(edge.source);
          const b = byId.get(edge.target);
          if (!a || !b) return null;
          const isNear = edge.source === chosen || edge.target === chosen;
          return (
            <line
              key={`${edge.source}:${edge.relation}:${edge.target}`}
              x1={a.x} y1={a.y} x2={b.x} y2={b.y}
              stroke={isNear ? "var(--color-outline)" : "var(--color-line)"}
              opacity={chosen && !isNear ? 0.35 : 1}
              strokeWidth={isNear ? 1.5 : 1}
            />
          );
        })}
        {nodes.map((n) => <Mark key={n.id} node={n} isChosen={n.id === chosen} isNamed={isNamed(n.id)} faded={faded(n.id)} onChoose={onChoose} />)}
      </svg>
      <div className="absolute right-4 bottom-4 flex overflow-hidden rounded-sm border border-line bg-paper type-label">
        <button type="button" aria-label="Zoom out" className="px-3 py-1.5 hover:bg-low" onClick={() => { zoom(1.3); }}>−</button>
        <button type="button" className="border-x border-line px-3 py-1.5 hover:bg-low" onClick={() => { setView(start); onChoose(null); }}>Reset</button>
        <button type="button" aria-label="Zoom in" className="px-3 py-1.5 hover:bg-low" onClick={() => { zoom(0.77); }}>+</button>
      </div>
    </>
  );
}

function Mark({ node, isChosen, isNamed, faded, onChoose }: { node: Placed; isChosen: boolean; isNamed: boolean; faded: boolean; onChoose: (id: string) => void }) {
  const r = radius(node);
  const isPaper = node.kind === "paper";
  const isDataset = node.kind === "dataset";
  const label = labelOf(node);
  const group = groupOf(node.kind);
  const stroke = isChosen ? { stroke: "var(--color-ink)", strokeWidth: 2 } : { stroke: isDataset ? "var(--color-outline)" : "none" };
  return (
    <g
      role="button"
      tabIndex={0}
      aria-label={`${group?.one ?? node.kind}: ${node.name}`}
      aria-pressed={isChosen}
      transform={`translate(${node.x} ${node.y})`}
      opacity={faded ? 0.25 : 1}
      className="cursor-pointer"
      onClick={() => { onChoose(node.id); }}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onChoose(node.id);
        }
      }}
    >
      <title>{node.name}</title>
      {isDataset ? (
        <rect x={-label.length * 3 - 7} y={-10} width={label.length * 6 + 14} height={20} rx={4} fill={group?.color} {...stroke} />
      ) : (
        <circle r={r} fill={group?.color} {...stroke} />
      )}
      {(isNamed || isDataset) && <text
        textAnchor="middle"
        y={isDataset ? 3.5 : r + 12}
        fill="var(--color-ink)"
        stroke={isDataset ? "none" : "var(--color-paper)"}
        strokeWidth={3}
        paintOrder="stroke"
        style={{ font: isPaper ? "500 10px var(--font-serif)" : isDataset ? "400 9.5px var(--font-mono)" : "400 9px var(--font-sans)" }}
      >
        {label}
      </text>}
    </g>
  );
}

function Side({
  node,
  edges,
  byId,
  onChoose,
}: {
  node: Placed;
  edges: Schemas["GraphEdge"][];
  byId: Map<string, Placed>;
  onChoose: (id: string) => void;
}) {
  const isPaper = node.kind === "paper";
  const links = edges
    .filter((edge) => edge.source === node.id || edge.target === node.id)
    .map((edge) => ({ edge, other: byId.get(edge.source === node.id ? edge.target : edge.source) }))
    .sort((a, b) => b.edge.mentions - a.edge.mentions);
  // The facts of the papers involved hold the sentence behind each connection.
  const paperIds = isPaper
    ? [node.id]
    : links.map(({ edge }) => edge.source).filter((id) => byId.get(id)?.kind === "paper").slice(0, 8);
  const { data: facts = [] } = useQuery(factsQuery(paperIds));
  const paper = facts.find((p) => p.document_id === node.id);
  const evidence = (edge: Schemas["GraphEdge"]) =>
    facts.find((p) => p.document_id === edge.source)?.facts.find((fact) => fact.key === edge.target);
  const summary = paper?.facts.find((fact) => fact.kind === "approach");
  const papersInvolved = isPaper ? [node.id] : links.filter(({ other }) => other?.kind === "paper").map(({ edge }) => edge.source);

  return (
    <>
      <p className="type-mono text-soft">{groupOf(node.kind)?.one}</p>
      <h2 className="mt-1 type-headline-md">{node.name}</h2>
      {paper && <p className="mt-1 type-mono text-soft">{authorYear(paper)}</p>}
      {summary && <p className="mt-4 border-t border-line pt-4">{summary.name} <span className="type-mono text-clay">p. {summary.page_start}</span></p>}
      <h3 className="mt-6 mb-2 type-label-sm text-soft">Connected entities ({links.length})</h3>
      <ul className="mb-6 divide-y divide-line rounded-sm border border-line bg-paper">
        {links.map(({ edge, other }) => {
          if (!other) return null;
          const fact = evidence(edge);
          return (
            <li key={`${edge.source}:${edge.relation}:${edge.target}`} className="px-3.5 py-2.5">
              <button type="button" className="flex w-full justify-between gap-3 text-left hover:underline" onClick={() => { onChoose(other.id); }}>
                <span>{other.name}</span>
                <span className="shrink-0 type-mono text-clay">
                  {edge.target === node.id && edge.relation === "PAPER_CITES_PAPER" ? "cited by" : RELATIONS[edge.relation]}
                </span>
              </button>
              {fact && (
                <Link
                  to={`/papers/${edge.source}?page=${fact.page_start}&quote=${encodeURIComponent(fact.quote)}`}
                  className="mt-1 line-clamp-2 type-quote text-soft hover:text-ink"
                  title={fact.quote}
                >
                  “{fact.quote}” p. {fact.page_start}
                </Link>
              )}
            </li>
          );
        })}
      </ul>
      <ButtonLink look="primary" to="/room" state={{ papers: papersInvolved }} className="mt-auto">
        Open in Research Room
      </ButtonLink>
    </>
  );
}
