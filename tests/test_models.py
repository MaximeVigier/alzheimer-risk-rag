"""
Tests unitaires — registre des modèles (src/models.py) : noms de collection, préfixe de
requête des modèles instruct, gestion des clés inconnues. Aucun modèle n'est téléchargé.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

import models


def test_baseline_collection_keeps_v1_name():
    # Rétrocompatibilité : les index construits en v1 restent utilisables tels quels
    assert models.collection_name("fixed", "minilm") == "alzheimer_risk_fixed"


def test_other_embeddings_get_their_own_collection():
    assert models.collection_name("fixed", "qwen3-0.6b") == "alzheimer_risk_fixed__qwen3-0.6b"
    assert models.collection_name("semantic", "medembed") != models.collection_name("fixed", "medembed")


def test_unknown_keys_raise_clear_error():
    with pytest.raises(ValueError, match="Embedding inconnu"):
        models.get_embedding_spec("does-not-exist")
    with pytest.raises(ValueError, match="Reranker inconnu"):
        models.get_reranker_spec("does-not-exist")


def test_query_prompt_applied_to_queries_only(monkeypatch):
    seen = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            seen.extend(texts)

            class _Arr(list):
                def tolist(self):
                    return [[0.0] for _ in texts]

            return _Arr()

    monkeypatch.setitem(models._embed_models, "qwen3-0.6b", FakeModel())
    models.encode_query("APOE4 and sleep?", "qwen3-0.6b")
    models.encode_documents(["an abstract"], "qwen3-0.6b")

    assert seen[0].startswith("Instruct:") and seen[0].endswith("APOE4 and sleep?")
    assert seen[1] == "an abstract"  # les documents ne reçoivent pas d'instruction
