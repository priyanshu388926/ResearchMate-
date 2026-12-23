"""The graph in Neo4j. It is a copy of `graph_facts` and can be rebuilt at any time.

Entities such as "Random Forest" are shared by all papers, so every read takes the list of
papers the user may open and follows relationships from those papers only.
"""

from collections import defaultdict
from collections.abc import Collection, Sequence
from uuid import UUID

from neo4j import AsyncDriver, AsyncManagedTransaction
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.domain.models import DocumentStatus, DomainModel
from researchmate.graph.models import RELATION_TO, EntityKind, Relation
from researchmate.graph.vocabulary import entity_key
from researchmate.infra.db.models import DocumentRow, GraphFactRow

# Neo4j labels cannot be query parameters. These come from the enum, never from input.
LABELS = {kind: kind.value.capitalize() for kind in EntityKind}


class GraphNode(DomainModel):
    id: str
    kind: EntityKind
    name: str
    year: int | None = None


class GraphEdge(DomainModel):
    source: str
    target: str
    relation: Relation
    support: float | None
    mentions: int
    chunk_ids: tuple[UUID, ...]


class GraphView(DomainModel):
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]


class GraphStore:
    def __init__(self, driver: AsyncDriver, engine: AsyncEngine, *, space: str) -> None:
        self._driver = driver
        self._engine = engine
        # Lets tests share a server with development, like the prefix in Redis.
        self._space = space

    async def ensure(self) -> None:
        await self._driver.execute_query(
            "CREATE CONSTRAINT entity_key IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.space, e.key) IS UNIQUE"
        )

    async def sync_paper(self, document_id: UUID) -> int:
        """Replace one paper's relationships with what PostgreSQL has. Returns their number."""
        async with AsyncSession(self._engine) as session:
            document = await session.get(DocumentRow, document_id)
            facts = (
                await session.scalars(
                    select(GraphFactRow).where(GraphFactRow.document_id == document_id)
                )
            ).all()
        if document is None:
            await self.delete_paper(document_id)
            return 0

        grouped: dict[tuple[str, str], list[GraphFactRow]] = defaultdict(list)
        for fact in facts:
            grouped[fact.kind, fact.entity_key].append(fact)
        rows: dict[EntityKind, list[dict[str, object]]] = defaultdict(list)
        for (kind, key), found in grouped.items():
            scores = [fact.support for fact in found if fact.support is not None]
            rows[EntityKind(kind)].append(
                {
                    "key": key,
                    "name": found[0].name,
                    "support": max(scores) if scores else None,
                    "mentions": max(fact.mentions for fact in found),
                    "chunks": list(dict.fromkeys(str(fact.chunk_id) for fact in found)),
                    "extractors": sorted({fact.extractor for fact in found}),
                }
            )
        for author in document.authors:
            rows[EntityKind.AUTHOR].append(
                {
                    "key": entity_key(EntityKind.AUTHOR, author),
                    "name": author,
                    **{"support": None, "mentions": 1, "chunks": [], "extractors": ["metadata"]},
                }
            )

        async def write(transaction: AsyncManagedTransaction) -> None:
            await transaction.run(
                "MERGE (p:Entity {space: $space, key: $key}) "
                "SET p:Paper, p.name = $name, p.year = $year "
                "WITH p MATCH (p)-[old]->() DELETE old",
                space=self._space,
                key=str(document_id),
                name=document.title or document.filename,
                year=document.year,
            )
            for kind, items in rows.items():
                await transaction.run(
                    "MATCH (p:Paper {space: $space, key: $paper}) UNWIND $rows AS row "
                    "MERGE (e:Entity {space: $space, key: row.key}) "
                    f"ON CREATE SET e.name = row.name SET e:{LABELS[kind]} "
                    f"MERGE (p)-[r:{RELATION_TO[kind].value}]->(e) "
                    "SET r.support = row.support, r.mentions = row.mentions, "
                    "r.chunks = row.chunks, r.extractors = row.extractors",
                    space=self._space,
                    paper=str(document_id),
                    rows=items,
                )
            await self._drop_unused(transaction)

        async with self._driver.session() as graph:
            await graph.execute_write(write)
        return sum(len(items) for items in rows.values())

    async def _drop_unused(self, transaction: AsyncManagedTransaction) -> None:
        await transaction.run(
            "MATCH (e:Entity {space: $space}) WHERE NOT e:Paper AND NOT (e)--() DELETE e",
            space=self._space,
        )

    async def delete_paper(self, document_id: UUID) -> None:
        async def write(transaction: AsyncManagedTransaction) -> None:
            await transaction.run(
                "MATCH (p:Entity {space: $space, key: $key}) DETACH DELETE p",
                space=self._space,
                key=str(document_id),
            )
            await self._drop_unused(transaction)

        async with self._driver.session() as graph:
            await graph.execute_write(write)

    async def rebuild(self) -> int:
        """Clear this space and copy every ready paper from PostgreSQL."""
        await self.ensure()
        await self._driver.execute_query(
            "MATCH (e:Entity {space: $space}) DETACH DELETE e", space=self._space
        )
        async with AsyncSession(self._engine) as session:
            ids = (
                await session.scalars(
                    select(DocumentRow.id).where(DocumentRow.status == DocumentStatus.READY)
                )
            ).all()
        for document_id in ids:
            await self.sync_paper(document_id)
        return len(ids)

    async def view(
        self, papers: Collection[UUID], kinds: Collection[EntityKind], *, min_papers: int
    ) -> GraphView:
        """The given papers and what they are connected to.

        With `min_papers` of 2, only entities that at least two of the papers share are shown.
        """
        labels = [LABELS[kind] for kind in kinds]
        records, _, _ = await self._driver.execute_query(
            "MATCH (p:Paper {space: $space}) WHERE p.key IN $papers "
            "OPTIONAL MATCH (p)-[r]->(e:Entity) "
            "WHERE any(label IN labels(e) WHERE label IN $labels) "
            "AND (NOT e:Paper OR e.key IN $papers) "
            "AND (e:Paper OR COUNT { (q:Paper)-->(e) WHERE q.key IN $papers } >= $minimum) "
            "RETURN p.key AS paper, p.name AS title, p.year AS year, e.key AS key, "
            "e.name AS name, labels(e) AS labels, type(r) AS relation, r.support AS support, "
            "r.mentions AS mentions, r.chunks AS chunks",
            space=self._space,
            papers=[str(paper) for paper in papers],
            labels=labels,
            minimum=min_papers,
        )
        kinds_by_label = {label: kind for kind, label in LABELS.items()}
        nodes: dict[str, GraphNode] = {}
        edges = []
        for row in records:
            nodes[row["paper"]] = GraphNode(
                id=row["paper"], kind=EntityKind.PAPER, name=row["title"], year=row["year"]
            )
        for row in records:
            if row["key"] is None:
                continue
            if row["key"] not in nodes:
                label = next(label for label in row["labels"] if label in kinds_by_label)
                nodes[row["key"]] = GraphNode(
                    id=row["key"], kind=kinds_by_label[label], name=row["name"]
                )
            edges.append(
                GraphEdge(
                    source=row["paper"],
                    target=row["key"],
                    relation=Relation(row["relation"]),
                    support=row["support"],
                    mentions=row["mentions"],
                    chunk_ids=tuple(UUID(chunk) for chunk in row["chunks"]),
                )
            )
        return GraphView(nodes=tuple(nodes.values()), edges=tuple(edges))

    async def names_in(self, question: str, papers: Sequence[str]) -> list[str]:
        """Keys of entities named in the question, for names the vocabulary does not have."""
        records, _, _ = await self._driver.execute_query(
            "MATCH (p:Paper {space: $space})-->(e:Author|Model|Method|Dataset) "
            "WHERE p.key IN $papers AND size(e.name) > 3 "
            "AND $question CONTAINS toLower(e.name) RETURN DISTINCT e.key AS key",
            space=self._space,
            papers=papers,
            question=question.lower(),
        )
        return [row["key"] for row in records]

    async def evidence(
        self, papers: Sequence[str], entities: Sequence[str], targets: Sequence[Relation]
    ) -> list[tuple[UUID, float]]:
        """Passages reached from the question's entities, best first.

        One step: passages where a paper uses a named entity. Two steps: passages where those
        same papers state what was asked for, such as their datasets. An entity that few papers
        share says more, so it weighs more.
        """
        records, _, _ = await self._driver.execute_query(
            """
            MATCH (p:Paper {space: $space}) WHERE p.key IN $papers
            WITH collect(p) AS readable, count(p) AS total
            CALL (readable, total) {
                UNWIND $entities AS key
                MATCH (e:Entity {space: $space, key: key})
                WITH e, total, [p IN readable WHERE (p)-->(e)] AS linked
                WHERE size(linked) > 0
                WITH e, linked, log(1.0 + toFloat(total) / size(linked)) AS weight
                UNWIND linked AS p
                RETURN p, e, weight
            }
            WITH p, sum(weight) AS paper_weight, collect({entity: e, weight: weight}) AS matches
            CALL (p, paper_weight, matches) {
                UNWIND matches AS match
                WITH p, match, match.entity AS e
                MATCH (p)-[r]->(e)
                RETURN r.chunks AS chunks, match.weight AS score
                UNION ALL
                MATCH (p)-[r]->() WHERE type(r) IN $targets
                RETURN r.chunks AS chunks, paper_weight * coalesce(r.support, 0.5) AS score
            }
            UNWIND chunks AS chunk
            RETURN chunk, sum(score) AS score ORDER BY score DESC, chunk LIMIT 200
            """,
            space=self._space,
            papers=papers,
            entities=entities,
            targets=[target.value for target in targets],
        )
        return [(UUID(row["chunk"]), row["score"]) for row in records]

    async def stated(
        self, papers: Sequence[str], targets: Sequence[Relation]
    ) -> list[tuple[UUID, float]]:
        """Passages for a question that names no entity, such as "What are the limitations?"."""
        records, _, _ = await self._driver.execute_query(
            "MATCH (p:Paper {space: $space})-[r]->() "
            "WHERE p.key IN $papers AND type(r) IN $targets UNWIND r.chunks AS chunk "
            "RETURN chunk, sum(coalesce(r.support, 0.5)) AS score "
            "ORDER BY score DESC, chunk LIMIT 200",
            space=self._space,
            papers=papers,
            targets=[target.value for target in targets],
        )
        return [(UUID(row["chunk"]), row["score"]) for row in records]
