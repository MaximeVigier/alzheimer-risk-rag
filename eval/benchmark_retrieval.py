"""
Benchmark v2 du retrieval : grille (modèle d'embedding x reranker) sur le même jeu de test
de 36 questions que la v1. Mesure recall@3/5/10, MRR@10 et latence par requête.

Pas de LLM ici (ni générateur ni juge) : le recall se calcule de façon déterministe à partir
du PMID source attendu de chaque question. Rapide, gratuit, rejouable en CI.

Prérequis : un index par embedding testé (python src/embed.py --strategy fixed --embedding <clé>).

Usage:
    python eval/benchmark_retrieval.py --embeddings minilm,medembed,qwen3-0.6b \
        --rerankers msmarco-minilm,bge-v2-m3,qwen3-0.6b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieval import HybridRetriever  # noqa: E402
from run_eval import compute_recall_at_k, load_testset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Grille embedding x reranker (recall@k, MRR, latence)")
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default="fixed")
    parser.add_argument("--testset", default="eval/testset.jsonl")
    parser.add_argument("--embeddings", default="minilm,medembed,qwen3-0.6b")
    parser.add_argument("--rerankers", default="msmarco-minilm,bge-v2-m3,qwen3-0.6b")
    parser.add_argument("--out", default="eval/results/benchmark_retrieval_v2.json")
    args = parser.parse_args()

    testset = load_testset(args.testset)
    out_path = Path(args.out)
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for emb in args.embeddings.split(","):
        retriever = HybridRetriever(strategy=args.strategy, embedding=emb)
        # Modes sans reranker : une seule fois par embedding (sparse ne dépend pas de l'embedding)
        for mode in ("dense", "hybrid"):
            key = f"{emb}|{mode}"
            print(f"[bench] {key}")
            results[key] = {"embedding": emb, "mode": mode, "reranker": None} | compute_recall_at_k(
                retriever, testset, mode
            )
        for rr in args.rerankers.split(","):
            key = f"{emb}|hybrid_rerank|{rr}"
            print(f"[bench] {key}")
            results[key] = {"embedding": emb, "mode": "hybrid_rerank", "reranker": rr} | compute_recall_at_k(
                retriever, testset, "hybrid_rerank", reranker=rr
            )
        # Sauvegarde incrémentale : un run long interrompu ne perd pas les configurations déjà faites
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n-> {out_path}\n")
    print("| Embedding | Mode | Reranker | R@3 | R@5 | R@10 | MRR@10 | ms/requête |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results.values():
        print(
            f"| {r['embedding']} | {r['mode']} | {r['reranker'] or '-'} | {r['recall@3']:.2f} | "
            f"{r['recall@5']:.2f} | {r['recall@10']:.2f} | {r['mrr@10']:.3f} | {r['latency_ms_per_query']:.0f} |"
        )


if __name__ == "__main__":
    main()
