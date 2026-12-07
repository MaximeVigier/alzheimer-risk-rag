"""
Registre des modèles d'embedding et de reranking comparés dans le projet.

v1 utilisait un seul modèle de chaque type, codé en dur (MiniLM, 2021). La v2 les rend
interchangeables pour pouvoir les comparer sur le même banc d'évaluation (eval/run_eval.py)
et ne garder par défaut que ceux dont le gain est mesuré.

Chaque embedding a une clé courte, utilisée dans le nom de la collection ChromaDB : plusieurs
index peuvent coexister sur disque, un par (stratégie de chunking, modèle d'embedding).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EmbeddingSpec:
    key: str
    hf_name: str
    # Préfixe/instruction ajouté aux requêtes uniquement (les modèles « instruct » récents,
    # comme Qwen3-Embedding, sont entraînés avec une instruction côté requête).
    query_prompt: str | None = None
    model_kwargs: dict = field(default_factory=dict)
    note: str = ""


EMBEDDINGS: dict[str, EmbeddingSpec] = {
    "minilm": EmbeddingSpec(
        key="minilm",
        hf_name="sentence-transformers/all-MiniLM-L6-v2",
        note="Baseline v1 (2021), généraliste, 22M paramètres, 384 dimensions.",
    ),
    "medembed": EmbeddingSpec(
        key="medembed",
        hf_name="abhinand/MedEmbed-base-v0.1",
        note="Spécialisé médical (fine-tuning de bge-base sur données cliniques/PubMed), 110M.",
    ),
    "qwen3-0.6b": EmbeddingSpec(
        key="qwen3-0.6b",
        hf_name="Qwen/Qwen3-Embedding-0.6B",
        query_prompt=(
            "Instruct: Given a question about Alzheimer's disease risk factors, retrieve PubMed "
            "abstracts that answer it\nQuery: "
        ),
        note="Famille n°1 du classement MTEB Medical, instruct, 600M, 1024 dimensions.",
    ),
}


@dataclass(frozen=True)
class RerankerSpec:
    key: str
    hf_name: str
    note: str = ""


RERANKERS: dict[str, RerankerSpec] = {
    "msmarco-minilm": RerankerSpec(
        key="msmarco-minilm",
        hf_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        note="Baseline v1, cross-encoder généraliste 22M.",
    ),
    "bge-v2-m3": RerankerSpec(
        key="bge-v2-m3",
        hf_name="BAAI/bge-reranker-v2-m3",
        note="Cross-encoder multilingue 568M, référence open source des rerankers.",
    ),
    "qwen3-0.6b": RerankerSpec(
        key="qwen3-0.6b",
        hf_name="tomaarsen/Qwen3-Reranker-0.6B-seq-cls",
        note="Qwen3-Reranker 0.6B converti en cross-encoder de classification (sentence-transformers).",
    ),
}

# Modèles par défaut, surchargeables par variable d'environnement (API, Docker, démo).
DEFAULT_EMBEDDING = os.environ.get("RAG_EMBEDDING", "minilm")
DEFAULT_RERANKER = os.environ.get("RAG_RERANKER", "msmarco-minilm")


def get_embedding_spec(key: str | None = None) -> EmbeddingSpec:
    key = key or DEFAULT_EMBEDDING
    if key not in EMBEDDINGS:
        raise ValueError(f"Embedding inconnu '{key}'. Choix : {sorted(EMBEDDINGS)}")
    return EMBEDDINGS[key]


def get_reranker_spec(key: str | None = None) -> RerankerSpec:
    key = key or DEFAULT_RERANKER
    if key not in RERANKERS:
        raise ValueError(f"Reranker inconnu '{key}'. Choix : {sorted(RERANKERS)}")
    return RERANKERS[key]


def collection_name(strategy: str, embedding: str | None = None) -> str:
    """Nom de la collection ChromaDB. La baseline garde le nom v1 (rétrocompatibilité
    avec les index déjà construits), les autres modèles sont suffixés par leur clé."""
    spec = get_embedding_spec(embedding)
    base = f"alzheimer_risk_{strategy}"
    return base if spec.key == "minilm" else f"{base}__{spec.key}"


_embed_models: dict[str, object] = {}
_rerankers: dict[str, object] = {}


def load_embedding_model(key: str | None = None):
    spec = get_embedding_spec(key)
    if spec.key not in _embed_models:
        from sentence_transformers import SentenceTransformer

        _embed_models[spec.key] = SentenceTransformer(spec.hf_name, **spec.model_kwargs)
    return _embed_models[spec.key]


def encode_documents(texts: list[str], key: str | None = None, batch_size: int = 32) -> list[list[float]]:
    model = load_embedding_model(key)
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=batch_size).tolist()


def encode_query(query: str, key: str | None = None) -> list[float]:
    spec = get_embedding_spec(key)
    model = load_embedding_model(spec.key)
    text = (spec.query_prompt or "") + query
    return model.encode([text], normalize_embeddings=True).tolist()[0]


def load_reranker(key: str | None = None):
    spec = get_reranker_spec(key)
    if spec.key not in _rerankers:
        from sentence_transformers import CrossEncoder

        _rerankers[spec.key] = CrossEncoder(spec.hf_name)
    return _rerankers[spec.key]
