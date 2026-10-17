"""A configured embedding model that differs from the one that built the
collection must be caught, and must never drop the collection on its own.

The old check read the model from ChromaDB's internal ``_sysdb``, which
ChromaDB 1.x no longer has; the AttributeError was swallowed, so a changed
model_name went unnoticed and mixed incompatible vectors. Where a mismatch
was caught (embedding-function conflict), the collection was deleted at
client start-up. Now the model is recorded beside the index, a mismatch
fails closed with the data in place, and dropping needs
ZOTERO_MCP_ALLOW_MODEL_RESET=1.

Offline-safe: no embedding function is ever called. Documents are seeded with
precomputed vectors, and the OpenAI-compatible function only contacts its
endpoint on ``__call__``.
"""

import importlib.util
import json

import pytest

if importlib.util.find_spec("chromadb") is None:
    pytest.skip("chromadb not installed", allow_module_level=True)

from zotero_mcp.chroma_client import (
    MODEL_RECORD_FILE,
    ChromaClient,
    EmbeddingModelMismatchError,
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    monkeypatch.delenv("ZOTERO_MCP_ALLOW_MODEL_RESET", raising=False)
    monkeypatch.delenv("ZOTERO_EMBEDDING_MODEL", raising=False)


def _openai_client(path, model_name):
    return ChromaClient(
        collection_name="mismatch_test",
        persist_directory=str(path),
        embedding_model="openai",
        embedding_config={
            "model_name": model_name,
            "base_url": "http://127.0.0.1:9/v1",
            "api_key": "dummy",
        },
    )


def _seed(client, n=5):
    ids = [f"K{i:03d}" for i in range(n)]
    client.upsert_embeddings(
        documents=[f"body {i}" for i in range(n)],
        metadatas=[{"item_key": i} for i in ids],
        ids=ids,
        embeddings=[[float(i), 1.0, 2.0, 3.0] for i in range(n)],
    )
    return ids


def _count(path, model_name):
    return _openai_client(path, model_name).collection.count()


def test_same_model_reopens_without_error(tmp_path):
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))
    assert _count(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF") == 5


def test_base_url_change_alone_is_not_a_mismatch(tmp_path):
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))
    client = ChromaClient(
        collection_name="mismatch_test",
        persist_directory=str(tmp_path),
        embedding_model="openai",
        embedding_config={
            "model_name": "Qwen/Qwen3-Embedding-8B-GGUF",
            "base_url": "http://127.0.0.1:10/v1",
            "api_key": "dummy",
        },
    )
    assert client.collection.count() == 5


def test_model_name_change_fails_closed_and_keeps_data(tmp_path):
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))

    with pytest.raises(EmbeddingModelMismatchError, match="left untouched"):
        _openai_client(tmp_path, "user.Qwen3-Embedding-8B-Q5")

    assert _count(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF") == 5


def test_provider_conflict_fails_closed_and_keeps_data(tmp_path):
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))

    with pytest.raises(EmbeddingModelMismatchError):
        ChromaClient(
            collection_name="mismatch_test",
            persist_directory=str(tmp_path),
            embedding_model="default",
        )

    assert _count(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF") == 5


def test_existing_index_without_record_is_adopted_not_reset(tmp_path):
    """Indexes built before this check have no record: the first open
    records the configured model and keeps every document."""
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))
    (tmp_path / MODEL_RECORD_FILE).unlink()

    assert _count(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF") == 5
    record = json.loads((tmp_path / MODEL_RECORD_FILE).read_text())
    assert record["mismatch_test"]["model_name"] == "Qwen/Qwen3-Embedding-8B-GGUF"

    with pytest.raises(EmbeddingModelMismatchError):
        _openai_client(tmp_path, "other/model")


def test_explicit_opt_in_resets_collection(tmp_path, monkeypatch):
    _seed(_openai_client(tmp_path, "Qwen/Qwen3-Embedding-8B-GGUF"))

    monkeypatch.setenv("ZOTERO_MCP_ALLOW_MODEL_RESET", "1")
    client = _openai_client(tmp_path, "other/model")

    assert client.collection.count() == 0
    record = json.loads((tmp_path / MODEL_RECORD_FILE).read_text())
    assert record["mismatch_test"]["model_name"] == "other/model"
