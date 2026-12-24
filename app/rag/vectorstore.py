# Modified from entbappy's tutorial project. See NOTICE and CHANGES.md.
"""Passage search: Pinecone, or an in-memory keyword index in demo mode."""
import sqlite3
import time
from typing import Protocol

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from urllib3.util import Retry

from app.core.config import Settings, get_settings
from app.models import Audience, Passage, Role
from app.rag.matching import relevance

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
_UPSERT_BATCH = 100
_INDEX_WAIT_SECONDS = 60

class VectorStore(Protocol):
    location: str
    # Set when the version table must live and die with the stored passages.
    registry: sqlite3.Connection | None

    def add(self, passages: list[Passage]) -> None: ...

    def search(self, query: str, keys: list[str], limit: int) -> list[Passage]: ...

    def check_ready(self) -> None: ...


def version_key(passage_id: str) -> str:
    return passage_id.rsplit(":", 1)[0]


class MemoryStore:
    """Keyword search for demo mode. Everything, version table included, is lost on exit."""

    location = "memory"

    def __init__(self) -> None:
        self.registry = sqlite3.connect(":memory:", check_same_thread=False)
        self._passages: dict[str, Passage] = {}

    def add(self, passages: list[Passage]) -> None:
        self._passages.update({p.passage_id: p for p in passages})

    def search(self, query: str, keys: list[str], limit: int) -> list[Passage]:
        scored = []
        for passage in list(self._passages.values()):
            if version_key(passage.passage_id) not in keys:
                continue
            if score := relevance(query, passage.section, passage.text):
                scored.append((score, passage))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [passage for _, passage in scored[:limit]]

    def check_ready(self) -> None:
        """Nothing outside the process to check."""


class PineconeStore:
    registry = None

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.location = f"pinecone:{settings.pinecone_index_name}/{settings.pinecone_namespace}"
        self._index = None
        self._embeddings = None

    def add(self, passages: list[Passage]) -> None:
        index = self._connect()
        vectors = self._embedder().embed_documents([f"{p.section}\n{p.text}" for p in passages])
        records = [
            {
                "id": p.passage_id,
                "values": values,
                "metadata": {
                    **p.model_dump(mode="json", exclude={"passage_id"}),
                    "version_key": version_key(p.passage_id),
                },
            }
            for p, values in zip(passages, vectors, strict=True)
        ]
        for start in range(0, len(records), _UPSERT_BATCH):
            index.upsert(
                vectors=records[start : start + _UPSERT_BATCH],
                namespace=self._settings.pinecone_namespace,
            )

    def search(self, query: str, keys: list[str], limit: int) -> list[Passage]:
        response = self._connect(create=False).query(
            vector=self._embedder().embed_query(query),
            top_k=limit,
            filter={"version_key": {"$in": keys}},
            include_metadata=True,
            namespace=self._settings.pinecone_namespace,
        )
        # Passage ignores the extra version_key field in the metadata.
        return [Passage(passage_id=match.id, **match.metadata) for match in response.matches]

    def check_ready(self) -> None:
        self._embedder()
        try:
            self._check_index(self._client())
        except RuntimeError:
            raise
        except Exception as error:
            raise RuntimeError(f"Could not reach Pinecone ({type(error).__name__}).") from error

    def _client(self) -> Pinecone:
        if not self._settings.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY is missing.")
        client = Pinecone(api_key=self._settings.pinecone_api_key)
        # The SDK's own default is five retries. Set before it builds any connection pool.
        client._openapi_config.retries = Retry(total=1, allowed_methods=None)
        _limit_wait(client.db.index._index_api, self._settings.provider_timeout_seconds)
        return client

    def _embedder(self) -> OpenAIEmbeddings:
        if self._embeddings is None:
            if not self._settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is missing.")
            self._embeddings = OpenAIEmbeddings(
                model=self._settings.embedding_model,
                api_key=self._settings.openai_api_key,
                timeout=self._settings.provider_timeout_seconds,
                max_retries=1,
            )
        return self._embeddings

    def _dimension(self) -> int:
        model = self._settings.embedding_model
        if model not in EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                f"Unknown embedding model '{model}'. Add its size to EMBEDDING_DIMENSIONS."
            )
        return EMBEDDING_DIMENSIONS[model]

    def _check_index(self, client: Pinecone) -> None:
        """Refuse an index built differently. It is never changed or deleted here."""
        name, model = self._settings.pinecone_index_name, self._settings.embedding_model
        wanted = self._dimension()
        if not client.has_index(name):
            raise RuntimeError(
                f"Pinecone index '{name}' does not exist yet. Run python ingest_sample_kb.py."
            )
        info = client.describe_index(name)
        built_with = (info.to_dict().get("tags") or {}).get("embedding_model", model)
        if info.dimension != wanted or built_with != model:
            raise RuntimeError(
                f"Pinecone index '{name}' (size {info.dimension}, model {built_with}) does not "
                f"match EMBEDDING_MODEL '{model}' (size {wanted}). Set PINECONE_INDEX_NAME to a "
                "new name and publish the documents again, or restore the old EMBEDDING_MODEL."
            )

    def _connect(self, create: bool = True):
        if self._index is None:
            client = self._client()
            if create and not client.has_index(self._settings.pinecone_index_name):
                self._create_index(client)
            self._check_index(client)
            index = client.Index(self._settings.pinecone_index_name)
            _limit_wait(index._vector_api, self._settings.provider_timeout_seconds)
            self._index = index
        return self._index

    def _create_index(self, client: Pinecone) -> None:
        name = self._settings.pinecone_index_name
        client.create_index(
            name=name,
            dimension=self._dimension(),
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            tags={"embedding_model": self._settings.embedding_model},
        )
        deadline = time.monotonic() + _INDEX_WAIT_SECONDS
        while not client.describe_index(name).status["ready"]:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Pinecone index '{name}' is not ready yet. Try again.")
            time.sleep(1)


def _limit_wait(api, seconds: float) -> None:
    """Give every request of one Pinecone API object a timeout.

    The SDK waits forever by default, and its index checks take no timeout argument, so this
    wraps the connection pool underneath. It relies on SDK internals: the version is pinned
    and a test with a server that never replies fails if an upgrade breaks it.
    """
    pool = api.api_client.rest_client.pool_manager
    send = pool.request

    def send_with_timeout(*args, **kwargs):
        kwargs["timeout"] = kwargs.get("timeout") or seconds
        return send(*args, **kwargs)

    pool.request = send_with_timeout


_store: VectorStore | None = None
_store_settings: Settings | None = None


def get_store() -> VectorStore:
    """One store per loaded settings, so clearing the settings cache starts a fresh one."""
    global _store, _store_settings
    settings = get_settings()
    if _store is None or _store_settings is not settings:
        _store = MemoryStore() if settings.demo_mode else PineconeStore(settings)
        _store_settings = settings
    return _store


def search(query: str, role: Role) -> list[Passage]:
    # Imported here because policies imports this module to store passages.
    from app.services import policies

    keys = policies.readable_keys(role)
    if not keys:
        return []
    found = get_store().search(query, keys, get_settings().top_k)
    # Checked again in case the store ignored the filter or holds wrong metadata.
    return [
        p
        for p in found
        if version_key(p.passage_id) in keys
        and (role is Role.HR or p.audience is Audience.EMPLOYEE)
    ]


def check_ready() -> None:
    from app.services import policies

    get_store().check_ready()
    if not policies.active_versions(Role.HR):
        raise RuntimeError("No policies are published yet.")
