"""
Embeddings + indexation vectorielle dans ChromaDB.

Modèle d'embedding local (sentence-transformers) choisi dans le registre src/models.py :
pas d'appel API, gratuit et reproductible. Une collection ChromaDB par (stratégie, modèle),
pour comparer plusieurs modèles sur le même corpus sans tout réindexer.

Usage:
    python src/embed.py --strategy fixed                          # baseline (MiniLM)
    python src/embed.py --strategy fixed --embedding qwen3-0.6b   # autre modèle du registre
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import chromadb
from tqdm import tqdm

from models import EMBEDDINGS, collection_name, encode_documents, get_embedding_spec

CHROMA_DIR = "data/chroma"
BATCH_SIZE = 32


def build_index(chunks: list[dict], strategy: str, chroma_dir: str = CHROMA_DIR, embedding: str | None = None) -> None:
    spec = get_embedding_spec(embedding)
    client = chromadb.PersistentClient(path=chroma_dir)
    name = collection_name(strategy, spec.key)

    # Repart de zéro à chaque run pour rester reproductible
    try:
        client.delete_collection(name)
    except Exception:
        pass
    collection = client.create_collection(name=name, metadata={"strategy": strategy, "embedding": spec.hf_name})

    t0 = time.perf_counter()
    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"indexation ({strategy}, {spec.key})"):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        embeddings = encode_documents(texts, spec.key, batch_size=BATCH_SIZE)

        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "pmid": c["pmid"],
                    "title": c["title"],
                    "year": c["year"] or "",
                    "journal": c["journal"] or "",
                    "url": c["url"],
                    # Chroma n'accepte pas les listes en metadata -> on joint en string
                    "risk_categories": ",".join(c["risk_categories"]),
                }
                for c in batch
            ],
        )

    elapsed = time.perf_counter() - t0
    print(f"  -> collection '{name}' : {collection.count()} vecteurs indexés en {elapsed:.0f}s ({chroma_dir})")


def main():
    parser = argparse.ArgumentParser(description="Embedding + indexation ChromaDB des chunks")
    parser.add_argument("--strategy", choices=["fixed", "semantic", "both"], default="both")
    parser.add_argument("--embedding", choices=sorted(EMBEDDINGS), default=None, help="clé du registre src/models.py")
    parser.add_argument("--chunks-dir", default="data/processed")
    parser.add_argument("--chroma-dir", default=CHROMA_DIR)
    args = parser.parse_args()

    strategies = ["fixed", "semantic"] if args.strategy == "both" else [args.strategy]

    for strategy in strategies:
        chunks_path = Path(args.chunks_dir) / f"chunks_{strategy}.json"
        with open(chunks_path, encoding="utf-8") as f:
            chunks = json.load(f)
        print(f"[embed] stratégie={strategy}, {len(chunks)} chunks à indexer")
        build_index(chunks, strategy, args.chroma_dir, args.embedding)


if __name__ == "__main__":
    main()
