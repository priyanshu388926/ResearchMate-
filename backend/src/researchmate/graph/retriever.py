"""Finds passages through the knowledge graph."""

import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from researchmate.domain.models import RetrievalSource, ScoredChunk, SearchRequest
from researchmate.graph.models import Relation
from researchmate.graph.store import GraphStore
from researchmate.graph.vocabulary import entity_key, find_entities
from researchmate.infra.db.models import DocumentRow
from researchmate.retrieval.passages import document_conditions, load_ranked

# Words that say what kind of fact the question wants.
_WANTED: tuple[tuple[re.Pattern[str], tuple[Relation, ...]], ...] = (
    (
        re.compile(r"\b(?:datasets?|benchmarks?|data sets?)\b", re.I),
        (Relation.EVALUATES_ON_DATASET,),
    ),
    (
        re.compile(r"\b(?:limitations?|weakness\w*|drawbacks?|shortcomings?|future work)\b", re.I),
        (Relation.IDENTIFIES_LIMITATION,),
    ),
    (
        re.compile(r"\b(?:metrics?|performance|scores?|achieve[sd]?|evaluat\w+)\b", re.I),
        (Relation.REPORTS_METRIC,),
    ),
    (
        re.compile(r"\b(?:methods?|techniques?|approach\w*|models?|algorithms?)\b", re.I),
        (Relation.USES_METHOD, Relation.USES_MODEL, Relation.TAKES_APPROACH),
    ),
    (
        re.compile(r"\b(?:findings?|conclusions?|conclude[sd]?|results?|show[sn]?)\b", re.I),
        (Relation.REPORTS_FINDING,),
    ),
    (re.compile(r"\b(?:cite[sd]?|citations?)\b", re.I), (Relation.CITES_PAPER,)),
)


def wanted_relations(question: str) -> list[Relation]:
    found = [r for pattern, relations in _WANTED if pattern.search(question) for r in relations]
    return list(dict.fromkeys(found))


class GraphRetriever:
    """Returns nothing when the question names no known entity and asks for no kind of fact.

    That is normal for many questions, and the other retrievers still answer them.
    """

    def __init__(self, store: GraphStore, engine: AsyncEngine) -> None:
        self._store = store
        self._engine = engine

    async def search(self, request: SearchRequest) -> list[ScoredChunk]:
        async with AsyncSession(self._engine) as session:
            ids = await session.scalars(
                select(DocumentRow.id).where(
                    *document_conditions(request.scope.user_id, request.filters)
                )
            )
            papers = [str(document_id) for document_id in ids]
        if not papers:
            return []
        entities = {entity_key(m.kind, m.name) for m in find_entities(request.query)}
        entities.update(await self._store.names_in(request.query, papers))
        targets = wanted_relations(request.query)
        ranked = []
        if entities:
            ranked = await self._store.evidence(papers, sorted(entities), targets)
        elif targets:
            ranked = await self._store.stated(papers, targets)
        return await load_ranked(
            self._engine, request, ranked[: request.top_k], RetrievalSource.GRAPH
        )
