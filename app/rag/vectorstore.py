"""Passage search: Pinecone, or an in-memory keyword index in demo mode."""
import re
import sqlite3
import time
from typing import Protocol

from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

from app.core.config import Settings, get_settings
from app.models import Audience, Passage, Role

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
_UPSERT_BATCH = 100
_INDEX_WAIT_SECONDS = 60

# Words too common in questions and HR text to show that a passage is relevant.
_STOPWORDS = frozenset(
    "a an and any are as at be but by can company day do does employee for from get had has "  # noqa: SIM905
    "have here how i if in into is it many may me much my next of on or our per policy "
    "should so that the their there they this to us was we what when where which who why "
    "will with work would year you your".split()
)
_SYNONYMS = {"salary": "payroll", "pay": "payroll", "vacation": "annual", "wfh": "remote"}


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
        wanted = _words(query)
        scored = []
        for passage in list(self._passages.values()):
            if version_key(passage.passage_id) not in keys:
                continue
            in_heading = wanted & _words(passage.section)
            in_text = (wanted & _words(passage.text)) - in_heading
            # One stray word in the body is not enough to call a passage relevant.
            if in_heading or len(in_text) >= 2:
                scored.append((3 * len(in_heading) + len(in_text), passage))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [passage for _, passage in scored[:limit]]

    def check_ready(self) -> None:
        if not self._passages:
            raise RuntimeError("No policies are loaded.")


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
        return Pinecone(api_key=self._settings.pinecone_api_key)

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
            self._index = client.Index(self._settings.pinecone_index_name)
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
    get_store().check_ready()


def _words(text: str) -> set[str]:
    words = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _STOPWORDS:  # checked before trimming, so "this" does not become "thi"
            continue
        for ending in ("ing", "ly", "s"):
            if word.endswith(ending) and not word.endswith("ss") and len(word) > len(ending) + 2:
                word = word.removesuffix(ending)
                break
        if word not in _STOPWORDS:
            words.add(_SYNONYMS.get(word, word))
    return words
