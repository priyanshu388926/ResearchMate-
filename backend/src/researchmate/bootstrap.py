"""Builds the application's components from settings. Shared by the API, worker and tools."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from researchmate.core.config import Settings
from researchmate.documents.service import DocumentService
from researchmate.domain.ports import LocalEmbedder, Reranker
from researchmate.evaluation.service import EvaluationService
from researchmate.generation.entailment import NLIJudge, SupportJudge
from researchmate.generation.llm import LanguageModel, create_language_model
from researchmate.generation.service import AnswerWriter
from researchmate.generation.verifier import CitationVerifier
from researchmate.graph.pipeline import EnrichmentPipeline
from researchmate.graph.retriever import GraphRetriever
from researchmate.graph.service import GraphService
from researchmate.graph.store import GraphStore
from researchmate.infra.embeddings import SentenceTransformerEmbedder
from researchmate.infra.queue import JobQueue
from researchmate.infra.reranker import CrossEncoderReranker
from researchmate.infra.resources import Resources, open_resources
from researchmate.infra.search_index import ChunkIndex
from researchmate.infra.storage import FileStorage
from researchmate.ingestion.chunker import Chunker
from researchmate.ingestion.pipeline import IngestionPipeline
from researchmate.research.agents import AgentWorkflow
from researchmate.research.analyst import FactAnalyst
from researchmate.research.cache import AnswerCache
from researchmate.research.direct import DirectWorkflow
from researchmate.research.memory import SessionMemory
from researchmate.research.service import ResearchService
from researchmate.retrieval.local_bm25 import LocalBM25Retriever
from researchmate.retrieval.pipeline import RetrievalPipeline
from researchmate.retrieval.redis_search import DenseRetriever, RedisBM25Retriever
from researchmate.reviews.service import ReviewService
from researchmate.workspace.service import WorkspaceService


@dataclass(frozen=True)
class Services:
    settings: Settings
    resources: Resources
    engine: AsyncEngine
    queue: JobQueue
    enrich_queue: JobQueue
    graph: GraphStore
    knowledge: GraphService
    enrichment: EnrichmentPipeline
    index: ChunkIndex
    embedder: LocalEmbedder
    documents: DocumentService
    pipeline: IngestionPipeline
    retrieval: RetrievalPipeline
    model: LanguageModel
    verifier: CitationVerifier
    writer: AnswerWriter
    research: ResearchService
    reviews: ReviewService
    workspace: WorkspaceService
    evaluation: EvaluationService


@asynccontextmanager
async def open_services(
    settings: Settings,
    *,
    embedder: LocalEmbedder | None = None,
    reranker: Reranker | None = None,
    model: LanguageModel | None = None,
    judge: SupportJudge | None = None,
) -> AsyncIterator[Services]:
    async with open_resources(settings) as resources:
        embedder = embedder or SentenceTransformerEmbedder(
            settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            device=settings.model_device,
            batch_size=settings.embedding_batch_size,
        )
        chunker = Chunker(
            count_tokens=embedder.count_tokens,
            tokenizer_id=settings.embedding_model,
            size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        index = ChunkIndex(
            resources.redis,
            prefix=settings.redis_prefix,
            model_id=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            chunker=chunker.fingerprint,
        )
        storage = FileStorage(settings.storage_dir)
        queue = JobQueue(
            resources.redis,
            prefix=settings.redis_prefix,
            name="ingestion",
            reclaim_seconds=settings.job_reclaim_seconds,
        )
        enrich_queue = JobQueue(
            resources.redis,
            prefix=settings.redis_prefix,
            name="enrichment",
            reclaim_seconds=settings.job_reclaim_seconds,
        )
        graph = GraphStore(resources.neo4j, resources.engine, space=settings.redis_prefix)
        documents = DocumentService(resources.engine, storage, queue, index, graph, settings)
        retrieval = RetrievalPipeline(
            redis_bm25=RedisBM25Retriever(resources.redis, index, resources.engine),
            local_bm25=LocalBM25Retriever(resources.engine, index),
            dense=DenseRetriever(
                resources.redis,
                index,
                resources.engine,
                embedder,
                ef_runtime=settings.hnsw_ef_runtime,
            ),
            reranker=reranker
            or CrossEncoderReranker(settings.reranker_model, device=settings.model_device),
            graph=GraphRetriever(graph, resources.engine),
        )
        model = model or create_language_model(settings)
        judge = judge or NLIJudge(settings.entailment_model, device=settings.model_device)
        verifier = CitationVerifier(judge, threshold=settings.support_threshold)
        writer = AnswerWriter(model, verifier, documents)
        research = ResearchService(
            resources.engine,
            documents,
            {
                "direct": DirectWorkflow(retrieval, writer),
                "agents": AgentWorkflow(
                    retrieval,
                    writer,
                    model,
                    FactAnalyst(resources.engine, documents, model, verifier),
                ),
            },
            model,
            AnswerCache(
                resources.redis,
                index,
                embedder,
                prefix=settings.redis_prefix,
                threshold=settings.semantic_cache_threshold,
                ttl_seconds=int(settings.answer_cache_hours * 3600),
            ),
            SessionMemory(
                resources.redis,
                prefix=settings.redis_prefix,
                ttl_seconds=int(settings.session_memory_hours * 3600),
            ),
            settings,
        )
        reviews = ReviewService(resources.engine, documents, research, model, verifier, settings)
        try:
            yield Services(
                settings=settings,
                resources=resources,
                engine=resources.engine,
                queue=queue,
                enrich_queue=enrich_queue,
                graph=graph,
                knowledge=GraphService(resources.engine, documents, graph),
                enrichment=EnrichmentPipeline(
                    settings=settings,
                    engine=resources.engine,
                    store=graph,
                    judge=judge,
                    verifier=verifier,
                    model=model,
                ),
                index=index,
                embedder=embedder,
                documents=documents,
                pipeline=IngestionPipeline(
                    settings=settings,
                    engine=resources.engine,
                    storage=storage,
                    chunker=chunker,
                    embedder=embedder,
                    index=index,
                ),
                retrieval=retrieval,
                model=model,
                verifier=verifier,
                writer=writer,
                research=research,
                reviews=reviews,
                workspace=WorkspaceService(resources.engine, documents),
                evaluation=EvaluationService(resources.engine, documents, settings.evaluation_dir),
            )
        finally:
            await reviews.close()
            await research.close()
