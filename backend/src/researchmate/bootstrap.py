"""Builds the application's components from settings. Shared by the API, worker and tools."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine

from researchmate.core.config import Settings
from researchmate.documents.service import DocumentService
from researchmate.domain.ports import LocalEmbedder, Reranker
from researchmate.infra.embeddings import SentenceTransformerEmbedder
from researchmate.infra.queue import JobQueue
from researchmate.infra.reranker import CrossEncoderReranker
from researchmate.infra.resources import Resources, open_resources
from researchmate.infra.search_index import ChunkIndex
from researchmate.infra.storage import FileStorage
from researchmate.ingestion.chunker import Chunker
from researchmate.ingestion.pipeline import IngestionPipeline
from researchmate.retrieval.local_bm25 import LocalBM25Retriever
from researchmate.retrieval.pipeline import RetrievalPipeline
from researchmate.retrieval.redis_search import DenseRetriever, RedisBM25Retriever


@dataclass(frozen=True)
class Services:
    settings: Settings
    resources: Resources
    engine: AsyncEngine
    queue: JobQueue
    index: ChunkIndex
    embedder: LocalEmbedder
    documents: DocumentService
    pipeline: IngestionPipeline
    retrieval: RetrievalPipeline


@asynccontextmanager
async def open_services(
    settings: Settings, *, embedder: LocalEmbedder | None = None, reranker: Reranker | None = None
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
            reclaim_seconds=settings.job_reclaim_seconds,
        )
        yield Services(
            settings=settings,
            resources=resources,
            engine=resources.engine,
            queue=queue,
            index=index,
            embedder=embedder,
            documents=DocumentService(resources.engine, storage, queue, index, settings),
            pipeline=IngestionPipeline(
                settings=settings,
                engine=resources.engine,
                storage=storage,
                chunker=chunker,
                embedder=embedder,
                index=index,
            ),
            retrieval=RetrievalPipeline(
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
            ),
        )
