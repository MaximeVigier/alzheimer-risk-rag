"""
Comparaison de LLM générateurs sur le même pipeline RAG (même retrieval, même contexte,
même prompt) : un modèle médical spécialisé bat-il un généraliste récent ?

Deux phases séparées, pour ne jamais avoir deux gros modèles en VRAM en même temps
(16 Go de VRAM) :
  1. --phase generate : chaque générateur répond aux 36 questions, réponses mises en cache
     (eval/results/generations/<modèle>.jsonl). Reprise possible si interrompu.
  2. --phase judge    : le juge (gpt-oss:20b, distinct de tous les générateurs) note
     toutes les réponses en cache.

Métriques :
  - faithfulness (RAGAS) : chaque affirmation est-elle supportée par le contexte fourni ?
  - answer correctness (RAGAS, poids [1, 0]) : facticité vs réponse de référence du testset
  - citations valides (déterministe, sans LLM) : part des PMID cités qui figurent bien dans
    le contexte fourni (un PMID inventé = citation hallucinée)
  - taux de réponse avec au moins une citation, latence moyenne par question

Usage:
    python eval/compare_generators.py --phase generate --models qwen3:14b,medgemma2:e4b
    python eval/compare_generators.py --phase judge --models qwen3:14b,medgemma2:e4b
    python eval/compare_generators.py --phase report --models qwen3:14b,medgemma2:e4b
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import answer_question  # noqa: E402
from retrieval import HybridRetriever  # noqa: E402
from run_eval import load_testset  # noqa: E402

JUDGE_MODEL = "gpt-oss:20b"
GEN_DIR = Path("eval/results/generations")
OUT_PATH = Path("eval/results/compare_generators.json")


def _cache_path(model: str) -> Path:
    return GEN_DIR / f"{model.replace(':', '_').replace('/', '_')}.jsonl"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Phase 1 : génération
# ---------------------------------------------------------------------------


def generate(models: list[str], testset: list[dict], strategy: str, embedding: str | None) -> None:
    retriever = HybridRetriever(strategy=strategy, embedding=embedding)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    for model in models:
        path = _cache_path(model)
        done = {r["question"] for r in _read_jsonl(path)}
        todo = [it for it in testset if it["question"] not in done]
        print(f"[generate] {model} : {len(done)} en cache, {len(todo)} à générer")

        with open(path, "a", encoding="utf-8") as f:
            for item in tqdm(todo, desc=model):
                t0 = time.perf_counter()
                result = answer_question(item["question"], strategy=strategy, retriever=retriever, model=model)
                latency = time.perf_counter() - t0
                record = {
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "category": item["category"],
                    "edge_case": item.get("edge_case", False),
                    "answer": result["answer"],
                    "refused": result["refused"],
                    "sources_cited": result["sources_cited"],
                    "retrieved_pmids": [s["pmid"] for s in result["sources_retrieved"]],
                    "context": "\n\n".join(
                        f"[{s['pmid']}] {s['title']}\n{s['text']}" for s in result["sources_retrieved"]
                    ),
                    "latency_s": round(latency, 2),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()


# ---------------------------------------------------------------------------
# Phase 2 : jugement (LLM-as-judge, modèle distinct des générateurs)
# ---------------------------------------------------------------------------


def _metrics():
    # Imports paresseux : openai/ragas sont dans le groupe « eval », absents de la CI
    import openai
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerCorrectness, Faithfulness

    client = openai.AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    judge = llm_factory(JUDGE_MODEL, provider="openai", client=client, max_tokens=16384)
    return Faithfulness(llm=judge), AnswerCorrectness(llm=judge, weights=[1.0, 0.0])


async def judge(models: list[str]) -> None:
    if JUDGE_MODEL in models:
        raise SystemExit(f"Le juge {JUDGE_MODEL} ne peut pas être aussi générateur (biais d'auto-évaluation).")
    faithfulness, correctness = _metrics()

    for model in models:
        path = _cache_path(model)
        records = _read_jsonl(path)
        for r in tqdm(records, desc=f"judge {model}"):
            if "faithfulness" in r or r["refused"]:
                continue
            try:
                r["faithfulness"] = float(
                    (
                        await faithfulness.ascore(
                            user_input=r["question"], response=r["answer"], retrieved_contexts=[r["context"]]
                        )
                    ).value
                )
                r["correctness"] = float(
                    (
                        await correctness.ascore(
                            user_input=r["question"], response=r["answer"], reference=r["reference_answer"]
                        )
                    ).value
                )
            except Exception as e:  # noqa: BLE001 — une question en échec ne doit pas bloquer le run
                print(f"[warn] {model} / '{r['question'][:50]}...' : {e}")
            # Réécriture après chaque question : un run interrompu garde les notes déjà calculées
            path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 3 : rapport
# ---------------------------------------------------------------------------


def citation_validity(record: dict) -> float | None:
    """Part des PMID cités présents dans le contexte fourni (None si aucune citation)."""
    cited = record["sources_cited"]
    if not cited:
        return None
    retrieved = set(record["retrieved_pmids"])
    return sum(p in retrieved for p in cited) / len(cited)


def report(models: list[str]) -> dict:
    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 3) if values else None

    out = {"judge_model": JUDGE_MODEL, "models": {}}
    for model in models:
        records = [r for r in _read_jsonl(_cache_path(model)) if not r["refused"]]
        out["models"][model] = {
            "n": len(records),
            "faithfulness": mean(r.get("faithfulness") for r in records),
            "correctness": mean(r.get("correctness") for r in records),
            "citation_validity": mean(citation_validity(r) for r in records),
            "answers_with_citation": round(sum(bool(r["sources_cited"]) for r in records) / len(records), 3)
            if records
            else None,
            "latency_s_mean": mean(r["latency_s"] for r in records),
            "n_judged": sum("faithfulness" in r for r in records),
        }

    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("| Générateur | Faithfulness | Correctness | Citations valides | Réponses citées | Latence (s) | n |")
    print("|---|---|---|---|---|---|---|")
    for m, s in out["models"].items():
        print(
            f"| {m} | {s['faithfulness']} | {s['correctness']} | {s['citation_validity']} | "
            f"{s['answers_with_citation']} | {s['latency_s_mean']} | {s['n_judged']}/{s['n']} |"
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Comparaison de LLM générateurs sur le pipeline RAG")
    parser.add_argument("--phase", choices=["generate", "judge", "report", "all"], default="all")
    parser.add_argument("--models", required=True, help="modèles Ollama séparés par des virgules")
    parser.add_argument("--strategy", choices=["fixed", "semantic"], default="fixed")
    parser.add_argument("--embedding", default=None)
    parser.add_argument("--testset", default="eval/testset.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="n premières questions (test rapide)")
    args = parser.parse_args()

    models = args.models.split(",")
    testset = load_testset(args.testset)[: args.limit]

    if args.phase in ("generate", "all"):
        generate(models, testset, args.strategy, args.embedding)
    if args.phase in ("judge", "all"):
        asyncio.run(judge(models))
    if args.phase in ("report", "all"):
        report(models)


if __name__ == "__main__":
    main()
